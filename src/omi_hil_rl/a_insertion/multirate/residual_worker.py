"""Phase-2 background Residual RLPD online learner worker (pure PyTorch, zero ROS / SDK).

Watches an online collection run directory for newly persisted `native_episode.npz` files
(written atomically by observer.py when `--native-packets` is enabled), updates the bounded
ResidualActorHead + 4-Critic LayerNorm ensemble on GPU in ~1-2 s per episode, and atomically
publishes `latest_actor.json` for between-episode hot-reload by `actor.py --policy-index`.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

from .residual_rlpd import ResidualRLPDConfig, ResidualRLPDLearner


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def _load_native_npz(path: Path) -> tuple[dict, dict]:
    """Load a native-rate episode .npz into the exact dict layout expected by ResidualRLPDLearner."""
    with np.load(path, allow_pickle=True) as z:
        files = set(z.files)
        meta = {}
        if 'metadata' in files:
            try:
                meta = json.loads(str(z['metadata']))
            except Exception:
                meta = {}
        rgb = np.asarray(z['rgb'])
        state = np.asarray(z['state'], dtype=np.float32)
        state_count = np.asarray(z['state_count']) if 'state_count' in files else np.ones(state.shape, dtype=np.uint16)
        touch = np.asarray(z['touch'], dtype=np.float32)
        touch_count = np.asarray(z['touch_count']) if 'touch_count' in files else np.ones(touch.shape[:-2], dtype=np.uint16)
        anchors = np.asarray(z['anchors'], dtype=np.int64)
        actions = np.asarray(z['actions'], dtype=np.float32)
        n = len(anchors)
        rec = np.asarray(z['receipt_ok'], dtype=bool) if 'receipt_ok' in files else np.ones(n, dtype=bool)
        human = np.asarray(z['human'], dtype=bool) if 'human' in files else np.ones(n, dtype=bool)
        policy = np.asarray(z['policy'], dtype=bool) if 'policy' in files else (~human)
        pkt = np.asarray(z['pkt_present'], dtype=bool) if 'pkt_present' in files else np.ones(n, dtype=bool)
        success = bool(z['success']) if 'success' in files else bool(meta.get('success', False))
    ep = dict(
        rgb=rgb,
        state=state,
        state_count=state_count,
        touch=touch,
        touch_count=touch_count,
        anchors=anchors,
        actions=actions,
        receipt_ok=rec,
        human=human,
        policy=policy,
        pkt_present=pkt,
        success=success,
    )
    return ep, meta


def is_noisy_slip_success(
    ep_data: dict,
    *,
    max_jam_fz_n: float = 12.0,
    max_tactile_diff: float = 0.35,
    min_policy_action_z: float = -0.45,
) -> str | None:
    """Detect autonomous successes with severe wall impact, tactile slip, or emergency force-guard yanks."""
    st = ep_data.get('state')
    if st is not None and len(st) > 0:
        st_arr = np.asarray(st)
        sc = ep_data.get('state_count')
        if sc is not None:
            vz = np.asarray(sc)[..., 2] > 0
            peak_jam = float(max(0.0, -float(st_arr[..., 2][vz].min()))) if vz.any() else 0.0
        else:
            peak_jam = float(max(0.0, -float(st_arr[..., 2].min())))
        if peak_jam > max_jam_fz_n:
            return f'noisy_high_force_success({peak_jam:.1f}N)'
    tc = ep_data.get('touch')
    if tc is not None and len(tc) >= 3:
        tc_arr = np.asarray(tc, dtype=np.float32)
        base_tc = tc_arr[:3].mean(axis=0, keepdims=True)
        peak_tc = float(np.abs(tc_arr - base_tc).mean(axis=(1, 2, 3, 4)).max())
        if peak_tc > max_tactile_diff:
            return f'noisy_tactile_slip_success({peak_tc:.3f})'
    act = ep_data.get('actions')
    if act is not None and len(act) > 0 and min_policy_action_z < 0.0:
        act_arr = np.asarray(act, dtype=np.float32)
        pol = ep_data.get('policy')
        if pol is not None:
            pol_mask = np.asarray(pol, dtype=bool)
            pol_az = act_arr[pol_mask, 2] if pol_mask.any() else np.empty((0,), dtype=np.float32)
        else:
            pol_az = act_arr[:, 2]
        if len(pol_az) > 0:
            min_az = float(pol_az.min())
            if min_az < min_policy_action_z:
                return f'noisy_force_guard_rescue(min_az={min_az:+.2f})'
    return None


def classify_episode_outcome(summary: dict, meta: dict, ep_data: dict) -> tuple[str, bool]:
    """Classify an online/demo episode cleanly for RLPD Demo vs Online buffer admission."""
    outcome_raw = str(summary.get('outcome') or meta.get('outcome') or 'unknown')
    source = str(meta.get('source') or '')
    success = (outcome_raw == 'success') or bool(meta.get('success', False))
    human_intervened = bool(meta.get('human_intervened', False))

    if source == 'human_demo':
        return ('manual_success', True) if success else ('failure', False)
    if success:
        if human_intervened:
            return 'assisted_success', False
        # Guard: if 100% of nonzero executed actions were human, treat as pure demo
        nz = np.linalg.norm(ep_data['actions'], axis=-1) > 1e-6
        if nz.any() and bool(ep_data['human'][nz].all()):
            return 'manual_success', True
        return 'autonomous_success', False
    return 'failure', False


def resolve_seed_demo_paths(spec: Path) -> list[tuple[str, Path]]:
    """Resolve --seed-demos from a train_pool.json dict, a JSON list, or a directory of .npz files."""
    spec = Path(spec).resolve()
    out: list[tuple[str, Path]] = []
    if spec.is_dir():
        for p in sorted(spec.glob('*.npz')):
            out.append((p.stem, p))
        return out
    if spec.is_file() and spec.suffix == '.json':
        doc = json.loads(spec.read_text())
        if isinstance(doc, dict):
            for ep_id, info in doc.items():
                p = Path(info['path']) if isinstance(info, dict) and 'path' in info else Path(str(info))
                if p.exists():
                    out.append((str(ep_id), p))
        elif isinstance(doc, list):
            for item in doc:
                p = Path(item['path']) if isinstance(item, dict) and 'path' in item else Path(str(item))
                ep_id = item.get('id', p.stem) if isinstance(item, dict) else p.stem
                if p.exists():
                    out.append((str(ep_id), p))
    return out


class ResidualRLPDWorker:
    """Managed background loop for online Residual RLPD training and atomic actor snapshot publishing."""

    def __init__(
        self,
        base_checkpoint: Path,
        output_dir: Path,
        run_dirs: list[Path],
        *,
        seed_demos: list[Path] = (),
        fallback_native_dirs: list[Path] = (),
        exclude_episodes: list[str] = (),
        cfg: ResidualRLPDConfig = ResidualRLPDConfig(),
        device: str = 'cuda',
        seed: int = 42,
        warmup_updates: int = 2500,
        min_updates_per_episode: int = 40,
        max_updates_per_episode: int = 120,
        admit_eval: bool = False,
        publish_initial: bool = True,
        resume: bool = True,
        rollback_on_audit_fail: bool = True,
    ):
        self.base_checkpoint = Path(base_checkpoint).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_dirs = [Path(r).resolve() for r in run_dirs]
        self.seed_demos = [Path(s).resolve() for s in seed_demos]
        self.fallback_native_dirs = [Path(d).resolve() for d in fallback_native_dirs]
        self.exclude_episodes = tuple(str(x).strip() for x in exclude_episodes if str(x).strip())
        self.cfg = cfg
        self.device = device
        self.warmup_updates = int(warmup_updates)
        self.min_updates_per_episode = int(min_updates_per_episode)
        self.max_updates_per_episode = int(max_updates_per_episode)
        self.admit_eval = bool(admit_eval)
        self.publish_initial = bool(publish_initial)
        self.rollback_on_audit_fail = bool(rollback_on_audit_fail)

        self.learner = ResidualRLPDLearner(self.base_checkpoint, cfg=cfg, device=device, seed=seed)
        self.started_ns = time.time_ns()
        self.metrics_history: list[dict] = []
        self.last_metrics: dict = {}
        self.last_snapshot: dict = {}
        self.last_safety_audit: dict = {}
        self.skipped_episodes: dict[str, str] = {}
        self.errors: list[str] = []
        self.rollback_count: int = 0
        self.closed = False
        self.state_path = self.output_dir / 'learner_state.pt'
        self.metrics_log_path = self.output_dir / 'metrics.jsonl'

        self._needs_replay_backfill: bool = False
        if resume and self.state_path.exists():
            try:
                self.learner.load_learner_state(self.state_path)
                # Replay pools are not serialized in learner_state.pt; backfill them on initialize()
                # without re-running updates for already-processed episodes.
                self._needs_replay_backfill = len(self.learner.admitted_episodes) > 0
                if self.cfg.anchor_l2_weight > 0 and self.learner.anchor_actor is None and self.learner.actor_updates > 0:
                    self.learner.snapshot_anchor()
                idx_p = self.output_dir / 'latest_actor.json'
                if idx_p.is_file():
                    self.last_snapshot = json.loads(idx_p.read_text())
            except Exception as exc:
                self.errors.append(f'resume_skipped: {exc}')

        _atomic_write_json(
            self.output_dir / 'manifest.json',
            dict(
                schema='omi-a-stereo-residual-worker-manifest-v1',
                base_checkpoint=str(self.base_checkpoint),
                base_checkpoint_sha256=self.learner.base_checkpoint_sha256,
                run_dirs=[str(r) for r in self.run_dirs],
                seed_demos=[str(s) for s in self.seed_demos],
                device=str(self.learner.device),
                config=asdict(self.cfg),
                warmup_updates=self.warmup_updates,
                admit_eval=self.admit_eval,
                started_ns=self.started_ns,
            ),
        )

    def _find_native_file(self, ep_dir: Path, ep_id: str) -> Path | None:
        direct = ep_dir / 'native_episode.npz'
        if direct.is_file():
            return direct
        for fb in self.fallback_native_dirs:
            cand = fb / f'{ep_id}.npz'
            if cand.is_file():
                return cand
        return None

    def _record_metric(self, m: dict) -> None:
        self.last_metrics = dict(m)
        pt = dict(
            ts_ns=time.time_ns(),
            updates=int(m['updates']),
            actor_updates=int(m['actor_updates']),
            critic_loss=round(float(m['critic_loss']), 5),
            q_mean=round(float(m['q_mean']), 4),
            target_q_mean=round(float(m['target_q_mean']), 4),
            alpha=round(float(m['alpha']), 5),
            residual_l2=round(float(m.get('residual_l2', 0.0)), 5),
            demo_size=int(m['demo_size']),
            online_size=int(m['online_size']),
        )
        self.metrics_history.append(pt)
        self.metrics_history = self.metrics_history[-500:]
        with self.metrics_log_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(pt) + '\n')

    def write_status(self, *, failure: str | None = None) -> None:
        payload = dict(
            schema='omi-a-stereo-residual-worker-status-v1',
            updated_ns=time.time_ns(),
            started_ns=self.started_ns,
            closed=self.closed,
            failure=failure,
            device=str(self.learner.device),
            base_checkpoint=str(self.base_checkpoint),
            base_checkpoint_sha256=self.learner.base_checkpoint_sha256,
            learner_updates=self.learner.updates,
            actor_updates=self.learner.actor_updates,
            actor_warmup_remaining=max(0, self.cfg.critic_warmup_updates - self.learner.updates),
            demo_size=len(self.learner.demo_pool),
            online_size=len(self.learner.online_pool),
            admitted_count=len(self.learner.admitted_episodes),
            admitted_episodes=self.learner.admitted_episodes,
            skipped_episodes=self.skipped_episodes,
            metrics=self.last_metrics,
            metrics_history=self.metrics_history[-200:],
            latest_snapshot=self.last_snapshot,
            last_safety_audit=self.last_safety_audit,
            has_anchor=(self.learner.anchor_actor is not None),
            rollback_count=self.rollback_count,
            errors=self.errors[-20:],
        )
        _atomic_write_json(self.output_dir / 'status.json', payload)

    def load_seed_demos(self) -> int:
        added = 0
        for spec in self.seed_demos:
            for ep_id, p in resolve_seed_demo_paths(spec):
                if ep_id in self.learner.admitted_episodes:
                    continue
                try:
                    ep_data, meta = _load_native_npz(p)
                    if meta.get('training_excluded') and not self.admit_eval:
                        self.skipped_episodes[ep_id] = 'training_excluded'
                        continue
                    self.learner.admit_episode(ep_id, ep_data, outcome='manual_success', is_pure_demo=True)
                    added += 1
                except Exception as exc:
                    self.errors.append(f'seed {ep_id[:8]}: {exc}')
        return added

    def _backfill_resumed_online_episodes(self, resumed_ids: set[str]) -> int:
        """Reload previously admitted online episodes into replay pools after resume without re-training."""
        if not resumed_ids:
            return 0
        backfilled = 0
        for run_dir in self.run_dirs:
            ep_root = run_dir / 'episodes'
            if not ep_root.is_dir():
                continue
            summaries = sorted(ep_root.glob('*/summary.json'), key=lambda p: p.stat().st_mtime)
            for s_path in summaries:
                ep_dir = s_path.parent
                try:
                    summary = json.loads(s_path.read_text())
                except Exception:
                    continue
                ep_id = str(summary.get('id') or ep_dir.name)
                if ep_id not in resumed_ids or ep_id in self.learner.admitted_episodes:
                    continue
                if any(ep_id.startswith(pref) for pref in self.exclude_episodes):
                    self.skipped_episodes[ep_id] = 'explicitly_excluded'
                    continue
                native_p = self._find_native_file(ep_dir, ep_id)
                if native_p is None:
                    continue
                try:
                    ep_data, meta = _load_native_npz(native_p)
                    if (meta.get('evaluation_only') or meta.get('training_excluded')) and not self.admit_eval:
                        self.skipped_episodes[ep_id] = 'evaluation_only'
                        continue
                    outcome, is_pure_demo = classify_episode_outcome(summary, meta, ep_data)
                    if outcome == 'autonomous_success':
                        noisy_reason = is_noisy_slip_success(ep_data)
                        if noisy_reason is not None:
                            self.skipped_episodes[ep_id] = noisy_reason
                            continue
                    res = self.learner.admit_episode(ep_id, ep_data, outcome=outcome, is_pure_demo=is_pure_demo)
                    if not res.get('skipped'):
                        backfilled += 1
                except Exception as exc:
                    self.errors.append(f'backfill {ep_id[:8]}: {exc}')
        return backfilled

    def initialize(self) -> dict:
        resumed_ids: set[str] = set()
        if self._needs_replay_backfill:
            resumed_ids = set(self.learner.admitted_episodes.keys())
            self.learner.admitted_episodes.clear()
            self._needs_replay_backfill = False
        seed_added = self.load_seed_demos()
        resumed_online = self._backfill_resumed_online_episodes(resumed_ids)
        # Publish initial zero-residual snapshot immediately (exact base identity) before any actor update
        if self.publish_initial and not (self.output_dir / 'latest_actor.json').exists():
            self.last_snapshot = self.learner.export_actor_snapshot(self.output_dir, write_index=True)

        # Optional critic-only warmup so Q-network is calibrated before the first live episode arrives
        warm_steps = 0
        target_warm = min(self.warmup_updates, self.cfg.critic_warmup_updates)
        if len(self.learner.demo_pool) > 0 and self.learner.updates < target_warm:
            n_steps = target_warm - self.learner.updates
            for step_i in range(n_steps):
                m = self.learner.update_step()
                warm_steps += 1
                if step_i == n_steps - 1 or (step_i + 1) % 25 == 0:
                    self._record_metric(m)
            self.learner.save_learner_state(self.state_path)
            # Re-export index with updated critic counter (actor is still strictly zero-initialized!)
            self.last_snapshot = self.learner.export_actor_snapshot(self.output_dir, write_index=True)

        self.write_status()
        return dict(
            seed_added=seed_added,
            resumed_online=resumed_online,
            warm_steps=warm_steps,
            demo_size=len(self.learner.demo_pool),
            online_size=len(self.learner.online_pool),
        )

    def poll_once(self) -> dict:
        """Scan run directories for newly completed episodes, admit them, train, and publish."""
        new_eps = 0
        new_transitions = 0
        for run_dir in self.run_dirs:
            ep_root = run_dir / 'episodes'
            if not ep_root.is_dir():
                continue
            summaries = sorted(ep_root.glob('*/summary.json'), key=lambda p: p.stat().st_mtime)
            for s_path in summaries:
                ep_dir = s_path.parent
                try:
                    summary = json.loads(s_path.read_text())
                except Exception:
                    continue
                ep_id = str(summary.get('id') or ep_dir.name)
                if ep_id in self.learner.admitted_episodes or ep_id in self.skipped_episodes:
                    continue
                if any(ep_id.startswith(pref) for pref in self.exclude_episodes):
                    self.skipped_episodes[ep_id] = 'explicitly_excluded'
                    continue
                native_p = self._find_native_file(ep_dir, ep_id)
                if native_p is None:
                    # Do not mix 20 Hz legacy episode.npz into 100 Hz native StereoSpatial features
                    continue
                try:
                    ep_data, meta = _load_native_npz(native_p)
                    if (meta.get('evaluation_only') or meta.get('training_excluded')) and not self.admit_eval:
                        self.skipped_episodes[ep_id] = 'evaluation_only'
                        continue
                    outcome, is_pure_demo = classify_episode_outcome(summary, meta, ep_data)
                    if outcome == 'autonomous_success':
                        noisy_reason = is_noisy_slip_success(ep_data)
                        if noisy_reason is not None:
                            self.skipped_episodes[ep_id] = noisy_reason
                            continue
                    res = self.learner.admit_episode(ep_id, ep_data, outcome=outcome, is_pure_demo=is_pure_demo)
                    if not res.get('skipped'):
                        new_eps += 1
                        new_transitions += int(res.get('demo_added', 0)) + int(res.get('online_added', 0))
                except Exception as exc:
                    self.errors.append(f'admit {ep_id[:8]}: {exc}')

        steps_run = 0
        published = False
        rolled_back = False
        if new_transitions > 0 and (len(self.learner.demo_pool) > 0 or len(self.learner.online_pool) > 0):
            prev_actor_state = self.learner.snapshot_actor_state() if self.rollback_on_audit_fail else None
            n_updates = max(self.min_updates_per_episode, min(self.max_updates_per_episode, new_transitions * self.cfg.utd_ratio))
            for k in range(n_updates):
                m = self.learner.update_step()
                steps_run += 1
                if k == n_updates - 1 or (k + 1) % 20 == 0:
                    self._record_metric(m)
            self.last_safety_audit = self.learner.audit_actor_safety()
            if self.last_safety_audit.get('passed', False):
                self.last_snapshot = self.learner.export_actor_snapshot(self.output_dir, write_index=True)
                published = True
            else:
                if prev_actor_state is not None:
                    self.learner.restore_actor_state(prev_actor_state)
                    self.rollback_count += 1
                    rolled_back = True
                    self.errors.append(
                        f"safety_gate_blocked_and_rolled_back u={self.learner.updates}: {self.last_safety_audit.get('reason')}"
                    )
                else:
                    self.errors.append(
                        f"safety_gate_blocked u={self.learner.updates}: {self.last_safety_audit.get('reason')}"
                    )
            self.learner.save_learner_state(self.state_path)

        self.write_status()
        return dict(
            new_episodes=new_eps,
            new_transitions=new_transitions,
            updates_run=steps_run,
            published=published,
            rolled_back=rolled_back,
            safety_audit=self.last_safety_audit,
        )

    def run_forever(self, *, poll_seconds: float = 1.0) -> None:
        stop = {'flag': False}

        def _handle(*_):
            stop['flag'] = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, _handle)

        try:
            self.initialize()
            while not stop['flag']:
                self.poll_once()
                if stop['flag']:
                    break
                time.sleep(poll_seconds)
        except Exception as exc:
            self.closed = True
            self.write_status(failure=str(exc))
            raise
        finally:
            self.closed = True
            self.write_status()


def main(argv=None):
    ap = argparse.ArgumentParser(description='Phase-2 Residual RLPD background GPU learner (no ROS/SDK)')
    ap.add_argument('--base-checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--run', type=Path, action='append', required=True, help='Online run directory to watch (repeatable)')
    ap.add_argument('--seed-demos', type=Path, action='append', default=[], help='Seed demo manifest (.json) or native .npz dir')
    ap.add_argument('--fallback-native-dir', type=Path, action='append', default=[], help='Optional directory containing <ep_id>.npz')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--utd', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--critic-warmup', type=int, default=2500)
    ap.add_argument('--warmup-updates', type=int, default=2500)
    ap.add_argument('--min-updates-per-episode', type=int, default=40)
    ap.add_argument('--max-updates-per-episode', type=int, default=120)
    ap.add_argument('--n-step', type=int, default=8)
    ap.add_argument('--cql-weight', type=float, default=0.5)
    ap.add_argument('--demo-bc-weight', type=float, default=2.0)
    ap.add_argument('--demo-bc-no-brake-z', action='store_true')
    ap.add_argument('--max-failure-tail-steps', type=int, default=0)
    ap.add_argument('--residual-l2-weight', type=float, default=0.25)
    ap.add_argument('--actor-rot-l2-weight', type=float, default=0.0)
    ap.add_argument('--retreat-preserve-weight', type=float, default=0.0)
    ap.add_argument('--forward-speed-weight', type=float, default=0.0)
    ap.add_argument('--forward-speed-cap-dz', type=float, default=0.0)
    ap.add_argument('--forward-speed-min-base-z', type=float, default=0.16)
    ap.add_argument('--forward-speed-max-base-z', type=float, default=0.55)
    ap.add_argument('--forward-speed-xy-sigma', type=float, default=0.18)
    ap.add_argument('--forward-speed-rot-sigma', type=float, default=0.20)
    ap.add_argument('--anti-hover-weight', type=float, default=0.0)
    ap.add_argument('--anti-hover-target-z', type=float, default=0.22)
    ap.add_argument('--high-force-soft-weight', type=float, default=0.0)
    ap.add_argument('--high-force-soft-min-n', type=float, default=6.5)
    ap.add_argument('--high-force-soft-damp-frac', type=float, default=0.0)
    ap.add_argument('--latch-preserve-max-n', type=float, default=0.0)
    ap.add_argument('--actor-ema-tau', type=float, default=0.0)
    ap.add_argument('--actor-lr-decay-updates', type=int, default=0)
    ap.add_argument('--actor-lr-min-scale', type=float, default=0.35)
    ap.add_argument('--cql-online-weight', type=float, default=0.0)
    ap.add_argument('--actor-q-lcb-beta', type=float, default=0.0)
    ap.add_argument('--actor-q-norm-cap', type=float, default=0.0)
    ap.add_argument('--anchor-l2-weight', type=float, default=0.0)
    ap.add_argument('--fast-audit-max-mean-delta-z', type=float, default=0.032)
    ap.add_argument('--fast-audit-max-p95-delta-z', type=float, default=0.055)
    ap.add_argument('--no-rollback-on-audit-fail', action='store_true')
    ap.add_argument('--step-cost', type=float, default=-0.003)
    ap.add_argument('--lateral-force-penalty', type=float, default=0.005)
    ap.add_argument('--axial-force-penalty', type=float, default=0.012)
    ap.add_argument('--torque-penalty', type=float, default=0.025)
    ap.add_argument('--rot-action-penalty', type=float, default=0.015)
    ap.add_argument('--action-jerk-penalty', type=float, default=0.010)
    ap.add_argument('--smoothness-clip', type=float, default=0.18)
    ap.add_argument('--residual-scale', type=str, default='', help='Optional 6 comma-separated floats overriding DEFAULT_RESIDUAL_SCALE')
    ap.add_argument('--exclude-episode', action='append', default=[], help='Episode ID or prefix to skip (e.g., mislabeled button press)')
    ap.add_argument('--admit-eval', action='store_true', help='Allow admitting evaluation_only episodes (offline/warmup only)')
    ap.add_argument('--poll-seconds', type=float, default=1.0)
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--once', action='store_true', help='Initialize, process existing episodes once, and exit cleanly')
    args = ap.parse_args(argv)

    cfg_kwargs = dict(
        batch_size=args.batch_size,
        utd_ratio=args.utd,
        n_step=args.n_step,
        cql_weight=args.cql_weight,
        demo_bc_weight=args.demo_bc_weight,
        demo_bc_no_brake_z=args.demo_bc_no_brake_z,
        max_failure_tail_steps=args.max_failure_tail_steps,
        residual_l2_weight=args.residual_l2_weight,
        actor_rot_l2_weight=args.actor_rot_l2_weight,
        retreat_preserve_weight=args.retreat_preserve_weight,
        forward_speed_weight=args.forward_speed_weight,
        forward_speed_cap_dz=args.forward_speed_cap_dz,
        forward_speed_min_base_z=args.forward_speed_min_base_z,
        forward_speed_max_base_z=args.forward_speed_max_base_z,
        forward_speed_xy_sigma=args.forward_speed_xy_sigma,
        forward_speed_rot_sigma=args.forward_speed_rot_sigma,
        anti_hover_weight=args.anti_hover_weight,
        anti_hover_target_z=args.anti_hover_target_z,
        high_force_soft_weight=args.high_force_soft_weight,
        high_force_soft_min_n=args.high_force_soft_min_n,
        high_force_soft_damp_frac=args.high_force_soft_damp_frac,
        latch_preserve_max_n=args.latch_preserve_max_n,
        actor_ema_tau=args.actor_ema_tau,
        actor_lr_decay_updates=args.actor_lr_decay_updates,
        actor_lr_min_scale=args.actor_lr_min_scale,
        cql_online_weight=args.cql_online_weight,
        actor_q_lcb_beta=args.actor_q_lcb_beta,
        actor_q_norm_cap=args.actor_q_norm_cap,
        anchor_l2_weight=args.anchor_l2_weight,
        fast_audit_max_mean_delta_z=args.fast_audit_max_mean_delta_z,
        fast_audit_max_p95_delta_z=args.fast_audit_max_p95_delta_z,
        critic_warmup_updates=args.critic_warmup,
        step_cost=args.step_cost,
        lateral_force_penalty=args.lateral_force_penalty,
        axial_force_penalty=args.axial_force_penalty,
        torque_penalty=args.torque_penalty,
        rot_action_penalty=args.rot_action_penalty,
        action_jerk_penalty=args.action_jerk_penalty,
        smoothness_clip=args.smoothness_clip,
    )
    if args.residual_scale.strip():
        parts = tuple(float(x.strip()) for x in args.residual_scale.split(','))
        if len(parts) != 6 or any(v < 0 for v in parts) or not any(v > 0 for v in parts):
            raise ValueError('--residual-scale must contain 6 non-negative floats with at least one positive')
        cfg_kwargs['residual_scale'] = parts
    cfg = ResidualRLPDConfig(**cfg_kwargs)
    worker = ResidualRLPDWorker(
        base_checkpoint=args.base_checkpoint,
        output_dir=args.output,
        run_dirs=args.run,
        seed_demos=args.seed_demos,
        fallback_native_dirs=args.fallback_native_dir,
        exclude_episodes=args.exclude_episode,
        cfg=cfg,
        device=args.device,
        seed=args.seed,
        warmup_updates=args.warmup_updates,
        min_updates_per_episode=args.min_updates_per_episode,
        max_updates_per_episode=args.max_updates_per_episode,
        admit_eval=args.admit_eval,
        resume=not args.no_resume,
        rollback_on_audit_fail=not args.no_rollback_on_audit_fail,
    )
    if args.once:
        init_res = worker.initialize()
        poll_res = worker.poll_once()
        worker.closed = True
        worker.write_status()
        print(json.dumps(dict(init=init_res, poll=poll_res, updates=worker.learner.updates, actor_updates=worker.learner.actor_updates), indent=2), flush=True)
    else:
        print(f'RESIDUAL RLPD WORKER · device={worker.learner.device} · output={worker.output_dir}', flush=True)
        worker.run_forever(poll_seconds=args.poll_seconds)


if __name__ == '__main__':
    main()
