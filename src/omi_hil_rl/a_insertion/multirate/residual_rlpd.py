"""Online Residual HIL-RL (RLPD / HIL-SERL style) on top of a frozen StereoSpatial base policy.

Pure PyTorch learner and replay engine; never touches ROS, robot SDK, or robot hardware.
Key properties:
  - Frozen StereoSpatial base provides (latent [256], base_action [6]) per tick.
  - Zero-initialized bounded ResidualActorHead ensures exact base-policy identity at update=0.
  - Ensemble LayerNorm Critics + REDQ subset-min + 50/50 Demo/Online RLPD sampling.
  - Clean sparse terminal reward (+10 seated success, -0.5 failed/takeover boundary, -0.01/step).
  - Verified human Menu-takeover recovery segments enter the Demo Buffer directly.
  - Atomic immutable actor snapshots + lineage index for between-episode hot-reload in actor.py.
"""
import copy
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import PERIOD_NS, SCHEMA
from .stereo_spatial import (
    ARCHITECTURE,
    DEFAULT_RESIDUAL_SCALE,
    ResidualActorHead,
    StereoSpatialCachedPolicy,
    StereoSpatialPolicy,
    save_stereo_spatial_checkpoint,
)

RESIDUAL_INDEX_SCHEMA = 'omi-a-stereo-residual-index-v1'


@dataclass(frozen=True)
class ResidualRLPDConfig:
    residual_scale: tuple = DEFAULT_RESIDUAL_SCALE
    hidden_dim: int = 256
    num_critics: int = 4
    gamma: float = 0.99
    n_step: int = 8
    tau: float = 0.015
    critic_lr: float = 3e-4
    actor_lr: float = 5e-5
    alpha_lr: float = 3e-4
    initial_alpha: float = 0.01
    alpha_max: float = 0.05
    target_entropy: float = -6.0
    log_std_max: float = -1.5
    batch_size: int = 128
    demo_fraction: float = 0.5
    utd_ratio: int = 2
    actor_update_every: int = 4
    critic_warmup_updates: int = 2500
    demo_bc_weight: float = 2.0
    demo_bc_no_brake_z: bool = False       # never pull time-warped forward base_z backward toward slower raw demo_z
    max_failure_tail_steps: int = 0        # if > 0, cap long timeout/failure segments to last N steps
    residual_l2_weight: float = 0.25
    actor_rot_l2_weight: float = 0.0       # direct differentiable ||base_rot + delta_rot||^2 anti-binding regularizer
    retreat_preserve_weight: float = 0.0   # continuous base-retreat preservation: penalizes delta_z > 0 when base_z < 0
    forward_speed_weight: float = 0.0      # continuous force-gated forward-speed boost (bounded quadratic when forward_speed_cap_dz > 0)
    forward_speed_cap_dz: float = 0.0      # if > 0, use alignment- & speed-ceiling-gated bounded quadratic speed target (well-posed fixed point!)
    forward_speed_min_base_z: float = 0.16 # lower base_z ramp start for bounded speed boost (preserves slow mouth-alignment pause)
    forward_speed_max_base_z: float = 0.55 # upper base_z ceiling where bounded speed boost decays to 0 (prevents pre-impact/dive surge)
    forward_speed_xy_sigma: float = 0.18   # Gaussian XY-alignment gate width for bounded speed boost
    forward_speed_rot_sigma: float = 0.20  # Gaussian rotation-alignment gate width for bounded speed boost
    anti_hover_weight: float = 0.0         # unloaded aligned anti-hover nudge lifting slow crawl (0.005..0.22) toward calm probe speed
    anti_hover_target_z: float = 0.22      # calm probe speed target (~6.6 mm/s) for anti-hover nudge
    high_force_soft_weight: float = 0.0    # continuous soft-compliance pulling positive total_z down under heavy axial resistance
    high_force_soft_min_n: float = 6.5     # axial resistance onset (N) for high_force_soft compliance (7.2N preserves 5-6.7N latch click)
    high_force_soft_damp_frac: float = 0.0 # if > 0, lower-bound soft-compliance denominator by batch_size * damp_frac to prevent rare-frame gradient explosion
    latch_preserve_max_n: float = 0.0      # if > 0 (e.g. 6.2N), contact-focused normal-latch preservation keeping seating push positive
    actor_ema_tau: float = 0.0             # if > 0, maintain Polyak EMA actor for low-drift hot-reload deployment
    actor_lr_decay_updates: int = 0        # if > 0, gently decay online actor_lr over long runs
    actor_lr_min_scale: float = 0.35       # lower floor multiplier for online actor LR decay
    cql_online_weight: float = 0.0         # if > 0, extend distance-aware CQL OOD pessimism to online buffer transitions too
    actor_q_lcb_beta: float = 0.0          # if > 0, actor maximizes conservative LCB (Q_mean - beta * Q_std) across critic ensemble
    actor_q_norm_cap: float = 0.0          # if > 0, softly cap Q-term scale via cap / max(|Q|.mean(), cap) so Q growth never overwhelms BC/trust-region
    anchor_l2_weight: float = 0.0          # if > 0 and anchor_actor is snapshotted, trust-region L2 around verified warmed-up actor
    mouth_audit_min_delta_z: float = -0.008  # safety gate floor on low-force gentle mouth entry (when demo_bc_no_brake_z=True)
    mouth_audit_max_rev_rate: float = 0.15   # max fraction of gentle mouth entry frames reversed negative by residual
    latch_audit_min_delta_z: float = -0.055  # safety gate floor on 4.5-6.5N normal latch seating delta_z
    latch_audit_max_rev_rate: float = 0.25   # max fraction of 4.5-6.5N normal latch seating frames reversed negative
    fast_audit_max_mean_delta_z: float = 0.032  # safety gate cap on mean +delta_z during fast/skewed pre-impact approach
    fast_audit_max_p95_delta_z: float = 0.055   # safety gate cap on p95 +delta_z during fast/skewed pre-impact approach
    anchor_audit_max_l2: float = 0.045       # max mean L2 drift from frozen warmup anchor_actor when snapshotted
    cql_weight: float = 0.5
    cql_n_actions: int = 8
    cql_margin: float = 0.15
    success_reward: float = 10.0
    failure_penalty: float = -0.5
    step_cost: float = -0.003
    # Continuous, threshold-free smoothness & low-binding shaping terms (total << +10 terminal reward).
    # Zero hardcoded force thresholds: guides residual actor to align cleanly without head-on jamming or excess torque.
    lateral_force_penalty: float = 0.003   # per N of ||F_xy||_2
    axial_force_penalty: float = 0.003     # per N of max(0, -F_z) head-on mouth jamming resistance
    torque_penalty: float = 0.015          # per N*m of ||tau_xyz||_2
    rot_action_penalty: float = 0.010      # per ||a_rot||_2^2 (suppresses redundant post-entry ry/rx twist)
    action_jerk_penalty: float = 0.008     # per ||a_t - a_{t-1}||_2^2
    smoothness_clip: float = 0.18          # per-step cap so terminal +10.0 always dominates cleanly
    max_buffer_size: int = 100_000


def compute_step_smoothness_cost(
    state_tick: np.ndarray,
    state_valid_tick: np.ndarray,
    action_t: np.ndarray,
    prev_action_t: np.ndarray | None,
    cfg: ResidualRLPDConfig,
) -> tuple[float, dict]:
    """Compute a strictly continuous, threshold-free smoothness & compliance penalty for one tick.

    Returns (penalty >= 0, diagnostics dict with fxy_n, jam_fz_n, tau_nm, rot_act_l2, jerk_l2).
    """
    fxy_n = 0.0
    jam_fz_n = 0.0
    tau_nm = 0.0
    if state_tick is not None and state_valid_tick is not None and state_tick.shape[-1] >= 6:
        valid_w = np.asarray(state_valid_tick[:, :6], dtype=bool).all(axis=-1)
        if valid_w.any():
            w_mean = np.asarray(state_tick[valid_w, :6], dtype=np.float64).mean(axis=0)
            if np.isfinite(w_mean).all():
                fxy_n = float(np.linalg.norm(w_mean[:2]))
                jam_fz_n = float(max(0.0, -w_mean[2]))
                tau_nm = float(np.linalg.norm(w_mean[3:6]))

    act = np.asarray(action_t, dtype=np.float64)
    rot_l2 = float(np.linalg.norm(act[3:6]))
    jerk_l2 = float(np.linalg.norm(act - np.asarray(prev_action_t, dtype=np.float64))) if prev_action_t is not None else 0.0

    raw_cost = (
        cfg.lateral_force_penalty * fxy_n
        + cfg.axial_force_penalty * jam_fz_n
        + cfg.torque_penalty * tau_nm
        + cfg.rot_action_penalty * (rot_l2 * rot_l2)
        + cfg.action_jerk_penalty * (jerk_l2 * jerk_l2)
    )
    cost = float(min(max(raw_cost, 0.0), cfg.smoothness_clip)) if cfg.smoothness_clip > 0 else float(max(raw_cost, 0.0))
    return cost, dict(fxy_n=fxy_n, jam_fz_n=jam_fz_n, tau_nm=tau_nm, rot_l2=rot_l2, jerk_l2=jerk_l2, cost=cost)


class ResidualCriticEnsemble(nn.Module):
    """Ensemble of LayerNorm Q-networks evaluating Q(latent, base_action, total_action)."""

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256, num_critics: int = 4):
        super().__init__()
        in_dim = int(latent_dim) + 12  # latent + base_action(6) + total_action(6)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(num_critics)
        ])

    def forward(self, latent: torch.Tensor, base_action: torch.Tensor, total_action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([latent, base_action, total_action], dim=-1)
        return torch.cat([head(x) for head in self.heads], dim=-1)  # (B, E)


class TransitionPool:
    """Compact numpy ring buffer for (latent, base_action, action, reward, next_latent, next_base, bootstrap)."""

    def __init__(self, capacity: int = 100_000, latent_dim: int = 256):
        self.capacity = int(capacity)
        self.latent_dim = int(latent_dim)
        self.latent = np.zeros((capacity, latent_dim), dtype=np.float32)
        self.base_action = np.zeros((capacity, 6), dtype=np.float32)
        self.action = np.zeros((capacity, 6), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.next_latent = np.zeros((capacity, latent_dim), dtype=np.float32)
        self.next_base_action = np.zeros((capacity, 6), dtype=np.float32)
        self.bootstrap = np.zeros((capacity, 1), dtype=np.float32)
        self.jam_fz = np.zeros((capacity, 1), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def __len__(self) -> int:
        return self.size

    def add_batch(self, latent, base_action, action, reward, next_latent, next_base_action, bootstrap, jam_fz=None):
        n = len(action)
        if n == 0:
            return
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.latent[idx] = latent
        self.base_action[idx] = base_action
        self.action[idx] = action
        self.reward[idx, 0] = reward
        self.next_latent[idx] = next_latent
        self.next_base_action[idx] = next_base_action
        self.bootstrap[idx, 0] = bootstrap
        self.jam_fz[idx, 0] = 0.0 if jam_fz is None else jam_fz
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return dict(
            latent=self.latent[idx],
            base_action=self.base_action[idx],
            action=self.action[idx],
            reward=self.reward[idx],
            next_latent=self.next_latent[idx],
            next_base_action=self.next_base_action[idx],
            bootstrap=self.bootstrap[idx],
            jam_fz=self.jam_fz[idx],
        )


@torch.inference_mode()
def encode_episode_for_residual(base_policy: StereoSpatialCachedPolicy, ep_data: dict):
    """Run frozen StereoSpatialCachedPolicy or StereoTacFormerCachedPolicy causally across an episode."""
    if hasattr(base_policy, 'predict_episode_actions') and not hasattr(base_policy.model, 'frame_offsets'):
        return base_policy.predict_episode_actions(ep_data, ignore_residual=True)
    model = base_policy.model.eval()
    device = base_policy.device
    use_amp = False

    rgb = ep_data['rgb']
    state = ep_data['state']
    sm = ep_data['state_count'] > 0
    touch = ep_data['touch']
    tm = ep_data['touch_count'] > 0
    anchors = ep_data['anchors']
    n = len(anchors)
    pkt = ep_data['pkt_present'] if 'pkt_present' in ep_data else np.ones(n, dtype=bool)

    from .stereo_spatial import WRENCH_COLS, WINDOW
    w_cols = list(WRENCH_COLS)

    # Batch-encode single frames & wrench ticks for speed, then run exact causal history fusion
    vis_all = []
    w_all = []
    for i0 in range(0, n, 64):
        i1 = min(n, i0 + 64)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            vis_all.append(model.encode_single_frame_vision(torch.from_numpy(rgb[i0:i1]).to(device)))
            st_c = torch.from_numpy(state[i0:i1, :, w_cols].astype(np.float32)).to(device)
            sm_c = torch.from_numpy(sm[i0:i1, :, w_cols]).to(device)
            w_all.append(model.encode_wrench_tick(st_c, sm_c))
    vis_all = torch.cat(vis_all, dim=0)
    w_all = torch.cat(w_all, dim=0)

    latents = np.zeros((n, model.latent_dim), dtype=np.float32)
    base_actions = np.zeros((n, 6), dtype=np.float32)

    vis_hist, w_hist, chunk_hist = [], [], []
    max_vis = max(1, -min(model.frame_offsets) + 1)
    last_a = None
    for i in range(n):
        if not pkt[i]:
            vis_hist.clear(); w_hist.clear(); chunk_hist.clear(); last_a = None
            continue
        if last_a is not None and abs(int(anchors[i]) - last_a - PERIOD_NS) > PERIOD_NS // 2:
            vis_hist.clear(); w_hist.clear(); chunk_hist.clear()
        vis_hist.append(vis_all[i])
        if len(vis_hist) > max_vis:
            vis_hist.pop(0)
        w_hist.append(w_all[i])
        if len(w_hist) > WINDOW:
            w_hist.pop(0)

        m = len(vis_hist)
        vis_stack = torch.stack([vis_hist[max(0, m - 1 + off)] for off in model.frame_offsets], dim=0).unsqueeze(0)
        ln = len(w_hist)
        w_seq = torch.zeros((1, WINDOW, 64), device=device, dtype=w_hist[0].dtype)
        w_valid = torch.zeros((1, WINDOW), device=device, dtype=torch.bool)
        w_seq[0, WINDOW - ln:] = torch.stack(w_hist, dim=0)
        w_valid[0, WINDOW - ln:] = True
        tc_t = torch.from_numpy(touch[i:i + 1].astype(np.float32)).to(device)
        tm_t = torch.from_numpy(tm[i:i + 1]).to(device)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            h = model.fuse_cached(vis_stack, w_seq, w_valid, tc_t, tm_t)
            ch = model.decode_chunk(h)[0].float().cpu().numpy()

        chunk_hist.append(ch)
        if len(chunk_hist) > model.chunk_k:
            chunk_hist.pop(0)
        if base_policy.use_temporal_ensemble:
            num = np.zeros(6, dtype=np.float64)
            den = 0.0
            for age, c_item in enumerate(reversed(chunk_hist)):
                wt = math.exp(-base_policy.temporal_ensemble_k * age)
                num += wt * c_item[age]
                den += wt
            act = (num / max(den, 1e-8)).astype(np.float32)
        else:
            act = chunk_hist[-1][0].astype(np.float32)

        latents[i] = h[0].float().cpu().numpy()
        base_actions[i] = act
        last_a = int(anchors[i])

    return latents, base_actions


class ResidualRLPDLearner:
    """HIL-SERL / RLPD residual learner operating on frozen StereoSpatial base features."""

    def __init__(self, base_checkpoint_path, cfg: ResidualRLPDConfig = ResidualRLPDConfig(),
                 device: str = 'cuda', seed: int = 42):
        self.base_checkpoint_path = Path(base_checkpoint_path).resolve()
        self.base_checkpoint_sha256 = hashlib.sha256(self.base_checkpoint_path.read_bytes()).hexdigest()
        self.base_pack = torch.load(self.base_checkpoint_path, map_location='cpu', weights_only=True)
        self.base_architecture = str(self.base_pack.get('architecture') or '')
        if self.base_architecture not in (ARCHITECTURE, 'stereo_tacformer_v1'):
            raise ValueError('ResidualRLPDLearner requires a stereo_spatial_v1 or stereo_tacformer_v1 base checkpoint')

        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        if self.base_architecture == 'stereo_tacformer_v1':
            from .stereo_tacformer import StereoTacFormerCachedPolicy
            self.base_policy = StereoTacFormerCachedPolicy.load(self.base_checkpoint_path, device=str(self.device))
        else:
            self.base_policy = StereoSpatialCachedPolicy.load(self.base_checkpoint_path, device=str(self.device))
        self.base_policy.model.requires_grad_(False).eval()
        latent_dim = self.base_policy.model.latent_dim

        self.actor = ResidualActorHead(
            latent_dim=latent_dim,
            hidden_dim=cfg.hidden_dim,
            residual_scale=cfg.residual_scale,
            log_std_max=cfg.log_std_max,
        ).to(self.device)
        self.ema_actor = copy.deepcopy(self.actor).requires_grad_(False).eval()
        self.anchor_actor: ResidualActorHead | None = None
        self.critics = ResidualCriticEnsemble(
            latent_dim=latent_dim,
            hidden_dim=cfg.hidden_dim,
            num_critics=cfg.num_critics,
        ).to(self.device)
        self.target_critics = copy.deepcopy(self.critics).requires_grad_(False).eval()

        self.critic_opt = torch.optim.AdamW(self.critics.parameters(), lr=cfg.critic_lr, weight_decay=1e-4)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg.actor_lr, weight_decay=1e-4)
        self.log_alpha = torch.tensor(math.log(cfg.initial_alpha), device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)

        self.demo_pool = TransitionPool(cfg.max_buffer_size, latent_dim)
        self.online_pool = TransitionPool(cfg.max_buffer_size, latent_dim)
        self.admitted_episodes = {}
        self.updates = 0
        self.actor_updates = 0

    def admit_episode(self, ep_id: str, ep_data: dict, *, outcome: str, is_pure_demo: bool = False):
        """Convert a recorded native episode into Demo / Online replay transitions with clean sparse credit.

        outcome: 'autonomous_success' | 'assisted_success' | 'manual_success' | 'failure'
        """
        if ep_id in self.admitted_episodes:
            return {'skipped': True, 'reason': 'already_admitted'}
        latents, base_actions = encode_episode_for_residual(self.base_policy, ep_data)

        anchors = ep_data['anchors']
        actions = ep_data['actions'].astype(np.float32)
        rec = ep_data['receipt_ok'].astype(bool)
        human = ep_data['human'].astype(bool)
        policy_mask = ep_data['policy'].astype(bool) if 'policy' in ep_data else (~human)
        n = len(anchors)
        pkt = ep_data['pkt_present'] if 'pkt_present' in ep_data else np.ones(n, dtype=bool)
        dt = np.diff(anchors)
        cont = np.abs(dt - PERIOD_NS) <= PERIOD_NS // 2

        # Use t+1 (110ms execution-aligned) action for observation t -> next observation t+1
        state = ep_data['state']
        sm = ep_data['state_count'] > 0
        demo_rows, online_rows = [], []
        diag_fxy, diag_jam_fz, diag_tau, diag_rot, diag_cost = [], [], [], [], []

        def pack_segment(indices, terminal_reward, *, to_demo: bool):
            if not indices:
                return
            rows = demo_rows if to_demo else online_rows
            last_k = len(indices) - 1
            prev_act = None
            step_r = np.zeros(len(indices), dtype=np.float64)
            for k, i in enumerate(indices):
                is_last = (k == last_k)
                nxt = i + 1 if (i + 1 < n and cont[i] and pkt[i + 1]) else i
                act_exec = actions[i + 1]
                smooth_cost, d_step = compute_step_smoothness_cost(state[nxt], sm[nxt], act_exec, prev_act, self.cfg)
                prev_act = act_exec
                diag_fxy.append(d_step['fxy_n'])
                diag_jam_fz.append(d_step['jam_fz_n'])
                diag_tau.append(d_step['tau_nm'])
                diag_rot.append(d_step['rot_l2'])
                diag_cost.append(smooth_cost)
                step_r[k] = self.cfg.step_cost - smooth_cost + (terminal_reward if is_last else 0.0)

            n_step = max(1, int(self.cfg.n_step))
            gamma = float(self.cfg.gamma)
            for k, i in enumerate(indices):
                act_exec = actions[i + 1]
                r_n = 0.0
                g_pow = 1.0
                last_j = 0
                for j in range(n_step):
                    if k + j >= len(indices):
                        break
                    if j > 0 and indices[k + j] != indices[k + j - 1] + 1:
                        break
                    r_n += g_pow * step_r[k + j]
                    g_pow *= gamma
                    last_j = j
                end_k = k + last_j
                end_i = indices[end_k]
                has_boot = (end_k + 1 < len(indices)) and (indices[end_k + 1] == end_i + 1)
                if has_boot:
                    nxt = indices[end_k + 1]
                    boot_gamma = gamma ** (last_j + 1)
                else:
                    nxt = end_i + 1 if (end_i + 1 < n and cont[end_i] and pkt[end_i + 1]) else end_i
                    boot_gamma = 0.0
                # Causal instantaneous axial resistance at state i (when Actor chooses action)
                jam_fz_i = 0.0
                if state is not None and sm is not None and state.shape[-1] >= 3:
                    vz_mask = np.asarray(sm[i, :, 2], dtype=bool)
                    if vz_mask.any():
                        fz_val = float(np.asarray(state[i, vz_mask, 2], dtype=np.float64).mean())
                        if np.isfinite(fz_val):
                            jam_fz_i = max(0.0, -fz_val)
                rows.append((latents[i], base_actions[i], act_exec, float(r_n), latents[nxt], base_actions[nxt], float(boot_gamma), float(jam_fz_i)))

        if is_pure_demo or outcome == 'manual_success':
            # Pure human demonstration: nonzero t+1 verified human actions enter Demo Buffer
            idx = [
                i for i in range(n - 1)
                if pkt[i] and cont[i] and rec[i + 1] and human[i + 1] and np.linalg.norm(actions[i + 1]) > 1e-6
            ]
            pack_segment(idx, self.cfg.success_reward, to_demo=True)

        elif outcome == 'autonomous_success':
            idx = [
                i for i in range(n - 1)
                if pkt[i] and cont[i] and rec[i + 1] and policy_mask[i + 1] and np.linalg.norm(actions[i + 1]) > 1e-6
            ]
            pack_segment(idx, self.cfg.success_reward, to_demo=False)

        elif outcome == 'assisted_success':
            # Split cleanly: failed policy prefix -> Online Buffer (no success credit, penalty at takeover)
            # Human recovery segment -> Demo Buffer (full sparse seated success reward!)
            hum_idx = [
                i for i in range(n - 1)
                if pkt[i] and cont[i] and rec[i + 1] and human[i + 1] and np.linalg.norm(actions[i + 1]) > 1e-6
            ]
            first_human = hum_idx[0] if hum_idx else n
            pol_idx = [
                i for i in range(min(n - 1, first_human))
                if pkt[i] and cont[i] and rec[i + 1] and policy_mask[i + 1] and np.linalg.norm(actions[i + 1]) > 1e-6
            ]
            cap = int(self.cfg.max_failure_tail_steps)
            if cap > 0 and len(pol_idx) > cap:
                pol_idx = pol_idx[-cap:]
            pack_segment(pol_idx, self.cfg.failure_penalty, to_demo=False)
            pack_segment(hum_idx, self.cfg.success_reward, to_demo=True)

        else:  # failure / timeout
            pol_idx = [
                i for i in range(n - 1)
                if pkt[i] and cont[i] and rec[i + 1] and policy_mask[i + 1] and np.linalg.norm(actions[i + 1]) > 1e-6
            ]
            cap = int(self.cfg.max_failure_tail_steps)
            if cap > 0 and len(pol_idx) > cap:
                pol_idx = pol_idx[-cap:]
            pack_segment(pol_idx, self.cfg.failure_penalty, to_demo=False)

        for pool, rows in ((self.demo_pool, demo_rows), (self.online_pool, online_rows)):
            if rows:
                pool.add_batch(
                    np.stack([r[0] for r in rows]),
                    np.stack([r[1] for r in rows]),
                    np.stack([r[2] for r in rows]),
                    np.array([r[3] for r in rows], dtype=np.float32),
                    np.stack([r[4] for r in rows]),
                    np.stack([r[5] for r in rows]),
                    np.array([r[6] for r in rows], dtype=np.float32),
                    jam_fz=np.array([r[7] for r in rows], dtype=np.float32),
                )

        summary = dict(
            outcome=outcome,
            demo_added=len(demo_rows),
            online_added=len(online_rows),
            mean_fxy_n=float(np.mean(diag_fxy)) if diag_fxy else 0.0,
            max_jam_fz_n=float(np.max(diag_jam_fz)) if diag_jam_fz else 0.0,
            max_tau_nm=float(np.max(diag_tau)) if diag_tau else 0.0,
            mean_tau_nm=float(np.mean(diag_tau)) if diag_tau else 0.0,
            mean_rot_act_l2=float(np.mean(diag_rot)) if diag_rot else 0.0,
            smoothness_cost_sum=float(np.sum(diag_cost)) if diag_cost else 0.0,
        )
        self.admitted_episodes[ep_id] = summary
        return summary

    def snapshot_anchor(self) -> None:
        """Freeze the current deployable residual actor as an online trust-region reference anchor."""
        self.anchor_actor = copy.deepcopy(self._deploy_actor()).requires_grad_(False).eval()

    def snapshot_actor_state(self) -> dict:
        """Capture lightweight in-memory actor/EMA/optimizer state for atomic safety-gate rollback."""
        return dict(
            actor={k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()},
            ema_actor={k: v.detach().cpu().clone() for k, v in self.ema_actor.state_dict().items()},
            log_alpha=float(self.log_alpha.detach().cpu()),
            actor_opt=copy.deepcopy(self.actor_opt.state_dict()),
            alpha_opt=copy.deepcopy(self.alpha_opt.state_dict()),
            actor_updates=int(self.actor_updates),
        )

    def restore_actor_state(self, snap: dict) -> None:
        """Restore actor/EMA/optimizer weights from an in-memory snapshot after a failed safety audit."""
        self.actor.load_state_dict({k: v.to(self.device) for k, v in snap['actor'].items()})
        self.ema_actor.load_state_dict({k: v.to(self.device) for k, v in snap['ema_actor'].items()})
        with torch.no_grad():
            self.log_alpha.fill_(float(snap['log_alpha']))
        self.actor_opt.load_state_dict(copy.deepcopy(snap['actor_opt']))
        self.alpha_opt.load_state_dict(copy.deepcopy(snap['alpha_opt']))
        self.actor_updates = int(snap['actor_updates'])

    def save_learner_state(self, path) -> str:
        """Atomically persist full learner weights & optimizer state for clean restart/resume."""
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            base_checkpoint_sha256=self.base_checkpoint_sha256,
            rlpd_config=asdict(self.cfg),
            updates=self.updates,
            actor_updates=self.actor_updates,
            admitted_episodes=self.admitted_episodes,
            actor=self.actor.state_dict(),
            ema_actor=self.ema_actor.state_dict(),
            anchor_actor=(self.anchor_actor.state_dict() if self.anchor_actor is not None else None),
            critics=self.critics.state_dict(),
            target_critics=self.target_critics.state_dict(),
            log_alpha=float(self.log_alpha.detach().cpu()),
            critic_opt=self.critic_opt.state_dict(),
            actor_opt=self.actor_opt.state_dict(),
            alpha_opt=self.alpha_opt.state_dict(),
        )
        tmp = path.with_suffix('.pt.pending')
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return str(path)

    def load_learner_state(self, path) -> dict:
        """Restore learner weights & optimizer state if lineage matches base checkpoint."""
        pack = torch.load(Path(path), map_location=self.device, weights_only=False)
        if pack.get('base_checkpoint_sha256') != self.base_checkpoint_sha256:
            raise ValueError('learner state base_checkpoint_sha256 mismatch')
        self.actor.load_state_dict(pack['actor'])
        if 'ema_actor' in pack:
            self.ema_actor.load_state_dict(pack['ema_actor'])
        else:
            self.ema_actor.load_state_dict(pack['actor'])
        if pack.get('anchor_actor') is not None:
            self.anchor_actor = copy.deepcopy(self.actor).requires_grad_(False).eval()
            self.anchor_actor.load_state_dict(pack['anchor_actor'])
        else:
            self.anchor_actor = None
        self.critics.load_state_dict(pack['critics'])
        self.target_critics.load_state_dict(pack['target_critics'])
        with torch.no_grad():
            self.log_alpha.fill_(float(pack['log_alpha']))
        self.critic_opt.load_state_dict(pack['critic_opt'])
        self.actor_opt.load_state_dict(pack['actor_opt'])
        self.alpha_opt.load_state_dict(pack['alpha_opt'])
        self.updates = int(pack['updates'])
        self.actor_updates = int(pack['actor_updates'])
        self.admitted_episodes = dict(pack.get('admitted_episodes', {}))
        return dict(updates=self.updates, actor_updates=self.actor_updates, admitted=len(self.admitted_episodes))

    def _sample_rlpd_batch(self):
        bs = self.cfg.batch_size
        has_demo = len(self.demo_pool) > 0
        has_online = len(self.online_pool) > 0
        if not has_demo and not has_online:
            raise RuntimeError('both replay pools are empty')
        if has_demo and has_online:
            n_demo = max(1, min(bs - 1, int(round(bs * self.cfg.demo_fraction))))
            n_online = bs - n_demo
            bd = self.demo_pool.sample(n_demo, self.rng)
            bo = self.online_pool.sample(n_online, self.rng)
            batch = {k: np.concatenate([bd[k], bo[k]], axis=0) for k in bd}
            is_demo = np.concatenate([np.ones(n_demo, dtype=bool), np.zeros(n_online, dtype=bool)])
        elif has_demo:
            batch = self.demo_pool.sample(bs, self.rng)
            is_demo = np.ones(bs, dtype=bool)
        else:
            batch = self.online_pool.sample(bs, self.rng)
            is_demo = np.zeros(bs, dtype=bool)
        out = {k: torch.from_numpy(v).to(self.device) for k, v in batch.items()}
        out['is_demo'] = torch.from_numpy(is_demo).to(self.device)
        return out

    def update_step(self) -> dict:
        b = self._sample_rlpd_batch()
        alpha = self.log_alpha.exp().detach()

        # 1. Critic ensemble update (REDQ / RLPD subset min of 2 critics + distance-aware CQL OOD pessimism)
        with torch.no_grad():
            next_delta, next_logp = self.actor(b['next_latent'], b['next_base_action'], deterministic=False)
            next_total = (b['next_base_action'] + next_delta).clamp(-1.0, 1.0)
            tq = self.target_critics(b['next_latent'], b['next_base_action'], next_total)
            sub = torch.randperm(self.cfg.num_critics, device=self.device)[:2]
            next_v = tq[:, sub].min(dim=-1, keepdim=True).values - alpha * next_logp
            # b['bootstrap'] carries exact gamma**h (or 0.0 at terminal/discontinuity)
            target_q = b['reward'] + b['bootstrap'] * next_v

        q_pred = self.critics(b['latent'], b['base_action'], b['action'])
        td_loss = F.smooth_l1_loss(q_pred, target_q.expand_as(q_pred), beta=1.0)

        cql_loss = torch.zeros((), device=self.device)
        if self.cfg.cql_weight > 0:
            if self.cfg.cql_online_weight > 0:
                cql_mask = torch.ones_like(b['is_demo'], dtype=torch.bool)
                cql_row_w = torch.where(
                    b['is_demo'],
                    torch.ones((), device=self.device),
                    torch.tensor(float(self.cfg.cql_online_weight), device=self.device),
                )
            else:
                cql_mask = b['is_demo']
                cql_row_w = None

            if cql_mask.any():
                lat_dm = b['latent'][cql_mask]
                base_dm = b['base_action'][cql_mask]
                act_dm = b['action'][cql_mask]
                B_dm = lat_dm.shape[0]
                K = max(2, int(self.cfg.cql_n_actions))
                K_rand = max(1, K // 2)
                K_pi = K - K_rand
                scale = self.actor.residual_scale
                rand_delta = torch.empty((B_dm, K_rand, 6), device=self.device).uniform_(-1.0, 1.0) * scale
                with torch.no_grad():
                    lat_pi = lat_dm.unsqueeze(1).expand(-1, K_pi, -1).reshape(B_dm * K_pi, -1)
                    base_pi = base_dm.unsqueeze(1).expand(-1, K_pi, -1).reshape(B_dm * K_pi, -1)
                    pi_delta, _ = self.actor(lat_pi, base_pi, deterministic=False)
                    pi_delta = pi_delta.reshape(B_dm, K_pi, 6)
                delta_ood = torch.cat([rand_delta, pi_delta], dim=1)
                act_ood = (base_dm.unsqueeze(1) + delta_ood).clamp(-1.0, 1.0)
                lat_rep = lat_dm.unsqueeze(1).expand(-1, K, -1).reshape(B_dm * K, -1)
                base_rep = base_dm.unsqueeze(1).expand(-1, K, -1).reshape(B_dm * K, -1)
                q_ood = self.critics(lat_rep, base_rep, act_ood.reshape(B_dm * K, 6)).reshape(B_dm, K, -1)
                scale_norm = scale.clamp_min(0.10)
                dist_demo = ((act_ood - act_dm.unsqueeze(1)) / scale_norm).norm(dim=-1, keepdim=True)
                dist_base = ((act_ood - base_dm.unsqueeze(1)) / scale_norm).norm(dim=-1, keepdim=True)
                dist = torch.minimum(dist_demo, dist_base).clamp(0.0, 2.5)
                q_in_ref = q_pred[cql_mask].detach().unsqueeze(1)
                ood_excess = F.relu(q_ood - (q_in_ref - self.cfg.cql_margin * dist))
                if cql_row_w is not None:
                    per_row = (dist * ood_excess.pow(2)).mean(dim=(1, 2))
                    cql_loss = (cql_row_w[cql_mask] * per_row).sum() / cql_row_w[cql_mask].sum().clamp_min(1e-6)
                else:
                    cql_loss = (dist * ood_excess.pow(2)).mean()

        critic_loss = td_loss + self.cfg.cql_weight * cql_loss
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), 5.0)
        self.critic_opt.step()
        self.updates += 1

        # Polyak target update
        with torch.no_grad():
            for src, dst in zip(self.critics.parameters(), self.target_critics.parameters()):
                dst.lerp_(src, self.cfg.tau)

        metrics = dict(
            updates=self.updates,
            actor_updates=self.actor_updates,
            critic_loss=float(td_loss.detach()),
            cql_loss=float(cql_loss.detach()),
            q_mean=float(q_pred.detach().mean()),
            q_std=float(q_pred.detach().std(dim=-1, unbiased=False).mean()),
            target_q_mean=float(target_q.mean()),
            alpha=float(alpha),
            demo_size=len(self.demo_pool),
            online_size=len(self.online_pool),
        )

        # 2. Delayed residual actor + alpha update after critic warmup
        if self.updates > self.cfg.critic_warmup_updates and self.updates % self.cfg.actor_update_every == 0:
            self.critics.requires_grad_(False)
            try:
                delta, logp = self.actor(b['latent'], b['base_action'], deterministic=False)
                # Straight-through clamp to [-1, 1] preserves gradients at boundary
                raw_total = b['base_action'] + delta
                total = raw_total + (raw_total.clamp(-1.0, 1.0) - raw_total).detach()
                q_ens = self.critics(b['latent'], b['base_action'], total)
                if self.cfg.actor_q_lcb_beta > 0:
                    q_pi = q_ens.mean(dim=-1, keepdim=True) - float(self.cfg.actor_q_lcb_beta) * q_ens.std(
                        dim=-1, unbiased=False, keepdim=True
                    )
                else:
                    q_pi = q_ens.mean(dim=-1, keepdim=True)
                q_scale = 1.0
                if self.cfg.actor_q_norm_cap > 0:
                    cap = float(self.cfg.actor_q_norm_cap)
                    q_scale = cap / q_pi.detach().abs().mean().clamp_min(cap)
                actor_loss = (alpha * logp - q_scale * q_pi).mean()

                det_delta_all, _ = self.actor(b['latent'], b['base_action'], deterministic=True)
                raw_scale = self.actor.residual_scale
                active = raw_scale > 0
                scale = raw_scale.clamp_min(1e-3)

                # Zero-centered residual trust region around the verified frozen base policy (active axes only)
                res_l2_pen = torch.zeros((), device=self.device)
                if self.cfg.residual_l2_weight > 0 and active.any():
                    res_l2_pen = (det_delta_all[:, active] / scale[active]).pow(2).mean()
                    actor_loss = actor_loss + self.cfg.residual_l2_weight * res_l2_pen

                # Online trust region around a verified frozen warmup anchor actor (optional)
                if self.cfg.anchor_l2_weight > 0 and self.anchor_actor is not None and active.any():
                    with torch.no_grad():
                        anc_delta, _ = self.anchor_actor(b['latent'], b['base_action'], deterministic=True)
                    anc_pen = ((det_delta_all[:, active] - anc_delta[:, active]) / scale[active]).pow(2).mean()
                    actor_loss = actor_loss + float(self.cfg.anchor_l2_weight) * anc_pen

                # Demo residual anchor on reachable demo / human-recovery delta (active axes only)
                demo_bc = torch.zeros((), device=self.device)
                if self.cfg.demo_bc_weight > 0 and b['is_demo'].any() and active.any():
                    dm = b['is_demo']
                    demo_act = b['action'][dm]
                    base_act = b['base_action'][dm]
                    target_delta = (demo_act - base_act).clamp(-raw_scale, raw_scale)
                    if self.cfg.demo_bc_no_brake_z:
                        non_retreat_fwd = (demo_act[:, 2] >= -0.01) & (base_act[:, 2] > 0.005)
                        tz = torch.where(non_retreat_fwd, target_delta[:, 2].clamp_min(0.0), target_delta[:, 2])
                        target_delta = torch.cat([target_delta[:, :2], tz.unsqueeze(-1), target_delta[:, 3:]], dim=-1)
                    demo_bc = F.smooth_l1_loss(det_delta_all[dm][:, active], target_delta[:, active], beta=0.05)
                    actor_loss = actor_loss + self.cfg.demo_bc_weight * demo_bc

                # Direct differentiable suppression of redundant rotational twisting (base_rot + delta_rot)
                if self.cfg.actor_rot_l2_weight > 0:
                    total_rot = b['base_action'][:, 3:6] + det_delta_all[:, 3:6]
                    actor_loss = actor_loss + self.cfg.actor_rot_l2_weight * total_rot.pow(2).mean()

                jam_fz = b['jam_fz'][:, 0]  # causal axial resistance max(0, -Fz) in Newtons
                base_a = b['base_action']
                det_total_z_all = base_a[:, 2] + det_delta_all[:, 2]

                # Continuous threshold-free preservation of base policy's retreat reflex (never push +delta_z against base_z < 0)
                if self.cfg.retreat_preserve_weight > 0 and bool(active[2].item()):
                    ret_w = F.relu(-base_a[:, 2])
                    ret_w_sum = ret_w.sum()
                    if ret_w_sum > 1e-6:
                        ret_pen = (ret_w * F.relu(det_delta_all[:, 2] / scale[2]).pow(2)).sum() / ret_w_sum
                        actor_loss = actor_loss + self.cfg.retreat_preserve_weight * ret_pen
                    # Contact-focused normal-latch preservation (when latch_preserve_max_n > 0):
                    # keeps normal 2.5..6.2N latch seating firmly positive against MLP spillover from >7N jams,
                    # while leaving heavy jamming (> 7.2N) completely free to unload/retreat!
                    if self.cfg.latch_preserve_max_n > 0:
                        fwd_light = (base_a[:, 2] > 0.005) & (jam_fz < float(self.cfg.latch_preserve_max_n))
                        if fwd_light.any():
                            floor_z = torch.where(
                                jam_fz[fwd_light] >= 2.5,
                                torch.minimum(0.45 * base_a[fwd_light, 2], torch.full_like(base_a[fwd_light, 2], 0.06)),
                                torch.zeros_like(base_a[fwd_light, 2]),
                            )
                            deficit = F.relu((floor_z - det_total_z_all[fwd_light]) / scale[2]).pow(2)
                            cw = torch.where(
                                jam_fz[fwd_light] >= 2.5,
                                torch.full_like(deficit, 10.0),
                                torch.ones_like(deficit),
                            )
                            rev_pen = (cw * deficit).sum() / cw.sum().clamp_min(16.0)
                            actor_loss = actor_loss + self.cfg.retreat_preserve_weight * rev_pen
                    elif self.cfg.demo_bc_no_brake_z:
                        fwd_pos = (base_a[:, 2] > 0.005) & (jam_fz < 5.5)
                        if fwd_pos.any():
                            rev_pen = F.relu(-det_total_z_all[fwd_pos] / scale[2]).pow(2).mean()
                            actor_loss = actor_loss + self.cfg.retreat_preserve_weight * rev_pen

                # Continuous force-compliance gated speed boost:
                # When forward_speed_cap_dz > 0, uses a well-posed alignment- & speed-ceiling-gated
                # one-sided quadratic target (zero gradient once delta_z >= target_dz -> drift-free fixed point!).
                if self.cfg.forward_speed_weight > 0 and bool(active[2].item()):
                    free_gate = torch.exp(-(jam_fz / 3.2).pow(2))
                    if self.cfg.forward_speed_cap_dz > 0:
                        rot_gate = torch.exp(
                            -(base_a[:, 3:6].norm(dim=-1) / max(float(self.cfg.forward_speed_rot_sigma), 1e-3)).pow(2)
                        )
                        xy_gate = torch.exp(
                            -(base_a[:, :2].norm(dim=-1) / max(float(self.cfg.forward_speed_xy_sigma), 1e-3)).pow(2)
                        )
                        lo_gate = torch.clamp((base_a[:, 2] - float(self.cfg.forward_speed_min_base_z)) / 0.16, 0.0, 1.0)
                        hi_gate = torch.clamp((float(self.cfg.forward_speed_max_base_z) - base_a[:, 2]) / 0.20, 0.0, 1.0)
                        speed_gate = free_gate * rot_gate * xy_gate * lo_gate * hi_gate
                        target_dz = float(self.cfg.forward_speed_cap_dz) * speed_gate
                        speed_pen = (speed_gate * F.relu((target_dz - det_delta_all[:, 2]) / scale[2]).pow(2)).mean()
                        actor_loss = actor_loss + float(self.cfg.forward_speed_weight) * speed_pen
                    else:
                        fwd_w = F.relu(base_a[:, 2]) * free_gate
                        actor_loss = actor_loss - self.cfg.forward_speed_weight * (fwd_w * (det_delta_all[:, 2] / scale[2])).mean()

                # Unloaded aligned anti-hover nudge: rescues empty-air 1mm/s stalling right in front of the socket
                # without interfering with lateral flight, large tilt/yaw turns, retreats, contact, or fast segments.
                if self.cfg.anti_hover_weight > 0 and bool(active[2].item()):
                    tgt_z = float(self.cfg.anti_hover_target_z)
                    free_h = torch.clamp((2.2 - jam_fz) / 1.4, 0.0, 1.0).pow(2)
                    xy_h = torch.clamp((0.20 - base_a[:, :2].norm(dim=-1)) / 0.12, 0.0, 1.0).pow(2)
                    rot_h = torch.clamp((0.24 - base_a[:, 3:6].norm(dim=-1)) / 0.14, 0.0, 1.0).pow(2)
                    active_fwd = ((base_a[:, 2] >= 0.005) & (b['bootstrap'][:, 0] > 0.0)).float()
                    slow_h = torch.clamp((tgt_z + 0.04 - base_a[:, 2]) / max(0.08, tgt_z), 0.0, 1.0)
                    hover_w = free_h * xy_h * rot_h * active_fwd * slow_h
                    hover_w_sum = hover_w.sum()
                    if hover_w_sum > 1e-4:
                        deficit = F.relu(tgt_z - det_total_z_all) / scale[2]
                        hover_pen = (hover_w * deficit.pow(2)).sum() / hover_w_sum
                        actor_loss = actor_loss + self.cfg.anti_hover_weight * hover_pen

                # Continuous heavy-resistance soft-compliance: strictly 0 during normal latch seating,
                # smoothly pulls positive total_z down when heavy jamming (-Fz > high_force_soft_min_n) hits.
                if self.cfg.high_force_soft_weight > 0 and bool(active[2].item()):
                    resist = F.relu(jam_fz - float(self.cfg.high_force_soft_min_n)) / 5.0
                    resist_sum = resist.sum()
                    if resist_sum > 1e-6:
                        if self.cfg.high_force_soft_damp_frac > 0:
                            denom = resist_sum.clamp_min(float(len(jam_fz)) * float(self.cfg.high_force_soft_damp_frac))
                        else:
                            denom = resist_sum
                        soft_pen = (resist * F.relu(det_total_z_all / scale[2]).pow(2)).sum() / denom
                        actor_loss = actor_loss + self.cfg.high_force_soft_weight * soft_pen

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 2.0)
                self.actor_opt.step()
                self.actor_updates += 1
                if self.cfg.actor_ema_tau > 0:
                    eff_tau = max(float(self.cfg.actor_ema_tau), 1.0 / max(1, self.actor_updates)) if self.actor_updates <= 20 else float(self.cfg.actor_ema_tau)
                    with torch.no_grad():
                        for pe, p in zip(self.ema_actor.parameters(), self.actor.parameters()):
                            pe.data.mul_(1.0 - eff_tau).add_(p.data, alpha=eff_tau)
                if self.cfg.actor_lr_decay_updates > 0 and self.actor_updates > 225:
                    lr_floor = float(self.cfg.actor_lr_min_scale)
                    decay_scale = max(lr_floor, 1.0 / (1.0 + float(self.actor_updates - 225) / float(self.cfg.actor_lr_decay_updates)))
                    new_lr = float(self.cfg.actor_lr) * decay_scale
                    for pg in self.actor_opt.param_groups:
                        pg['lr'] = new_lr
            finally:
                self.critics.requires_grad_(True)

            active_dims = max(1, int((self.actor.residual_scale > 0).sum().item()))
            eff_target_entropy = float(self.cfg.target_entropy) * (active_dims / 6.0)
            alpha_loss = -(self.log_alpha * (logp.detach() + eff_target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                max_log_alpha = math.log(max(float(self.cfg.alpha_max), 1e-4))
                self.log_alpha.clamp_(-9.0, max_log_alpha)

            metrics.update(
                actor_updates=self.actor_updates,
                actor_loss=float(actor_loss.detach()),
                demo_bc_loss=float(demo_bc.detach()),
                residual_l2=float(det_delta_all.detach().norm(dim=-1).mean()),
                alpha=float(self.log_alpha.exp().detach()),
            )
        return metrics

    def _deploy_actor(self) -> ResidualActorHead:
        return self.ema_actor if self.cfg.actor_ema_tau > 0 else self.actor

    @torch.inference_mode()
    def audit_actor_safety(
        self,
        *,
        n_samples: int = 256,
        max_mean_residual_l2: float = 0.22,
        min_forward_z: float = 0.05,
        min_forward_pass_rate: float = 0.98,
        min_mean_delta_z: float = -0.09,
        max_abs_mean_delta_xy: float = 0.020,
        max_abs_mean_delta_wz: float = 0.015,
        max_retreat_total_z: float = -0.005,
        min_retreat_pass_rate: float = 0.95,
    ) -> dict:
        """Deterministic pre-publish safety audit on replay states before hot-reloading on the robot.

        Verifies:
          - Overall residual norm & per-axis bias bounds (mean + p95 L2)
          - Forward-approach preservation (base_z >= 0.15)
          - Mouth-retreat preservation (base_z <= -0.035)
          - Gentle low-force mouth-entry anti-braking (0.015 <= base_z <= 0.10 & jam_fz < 3.0N)
          - Normal 4.5-6.5N latch-seating preservation (prevents high-force spillover reversal!)
          - Fast/skewed pre-impact approach surge cap (prevents Gate 13 / Gate 8 +Z plunge drift!)
          - Optional drift cap relative to frozen warmup anchor_actor
        """
        deploy_actor = self._deploy_actor()
        pool = self.demo_pool if len(self.demo_pool) > 0 else self.online_pool
        if len(pool) == 0:
            return dict(
                passed=True, reason='empty_pool', n_samples=0, mean_residual_l2=0.0, p95_residual_l2=0.0,
                mean_delta_z=0.0, forward_pass_rate=1.0, n_forward=0, retreat_pass_rate=1.0, n_retreat=0,
                mouth_mean_delta_z=0.0, mouth_rev_rate=0.0, n_mouth=0,
                latch_mean_delta_z=0.0, latch_rev_rate=0.0, n_latch=0,
                fast_mean_delta_z=0.0, fast_p95_delta_z=0.0, n_fast=0,
                anchor_drift_l2=0.0,
            )
        n = min(int(n_samples), len(pool))
        idx = np.linspace(0, len(pool) - 1, n, dtype=int)
        lat_np = pool.latent[idx]
        base_np = pool.base_action[idx]
        # Collect targeted safety buckets across both demo & online pools
        ret_lats, ret_bases = [], []
        mouth_lats, mouth_bases = [], []
        latch_lats, latch_bases = [], []
        fast_lats, fast_bases = [], []
        for p in (self.demo_pool, self.online_pool):
            if len(p) == 0:
                continue
            ps = len(p)
            ba_p = p.base_action[:ps]
            jf_p = p.jam_fz[:ps, 0]
            for mask, l_acc, b_acc in (
                (ba_p[:, 2] <= -0.035, ret_lats, ret_bases),
                ((ba_p[:, 2] >= 0.015) & (ba_p[:, 2] <= 0.10) & (jf_p < 3.0), mouth_lats, mouth_bases),
                ((jf_p >= 4.5) & (jf_p <= 6.5) & (ba_p[:, 2] >= 0.02) & (ba_p[:, 2] <= 0.25), latch_lats, latch_bases),
                (
                    ((ba_p[:, 2] >= 0.48) | ((ba_p[:, 2] >= 0.25) & (np.linalg.norm(ba_p[:, 3:6], axis=-1) >= 0.20)))
                    & (jf_p < 3.0),
                    fast_lats,
                    fast_bases,
                ),
            ):
                if mask.any():
                    midx = np.flatnonzero(mask)
                    if len(midx) > 64:
                        midx = midx[np.linspace(0, len(midx) - 1, 64, dtype=int)]
                    l_acc.append(p.latent[midx])
                    b_acc.append(p.base_action[midx])

        lat = torch.from_numpy(lat_np).to(self.device)
        base = torch.from_numpy(base_np).to(self.device)
        delta, _ = deploy_actor(lat, base, deterministic=True)
        delta_np = delta.detach().cpu().numpy()
        if not np.isfinite(delta_np).all():
            return dict(
                passed=False, reason='non_finite_residual', n_samples=n, mean_residual_l2=float('inf'),
                p95_residual_l2=float('inf'), mean_delta_z=0.0, forward_pass_rate=0.0, n_forward=0,
                retreat_pass_rate=0.0, n_retreat=0, mouth_mean_delta_z=0.0, mouth_rev_rate=1.0, n_mouth=0,
                latch_mean_delta_z=0.0, latch_rev_rate=1.0, n_latch=0,
                fast_mean_delta_z=0.0, fast_p95_delta_z=0.0, n_fast=0, anchor_drift_l2=float('inf'),
            )
        l2_norms = np.linalg.norm(delta_np, axis=-1)
        mean_l2 = float(l2_norms.mean())
        p95_l2 = float(np.percentile(l2_norms, 95))
        mean_vec = delta_np.mean(axis=0)
        mean_dz = float(mean_vec[2])
        max_abs_dxy = float(max(abs(mean_vec[0]), abs(mean_vec[1])))
        abs_dwz = float(abs(mean_vec[5]))

        anchor_drift_l2 = 0.0
        if self.anchor_actor is not None:
            anc_delta, _ = self.anchor_actor(lat, base, deterministic=True)
            anc_np = anc_delta.detach().cpu().numpy()
            anchor_drift_l2 = float(np.linalg.norm(delta_np - anc_np, axis=-1).mean())

        fwd_mask = base_np[:, 2] >= 0.15
        n_fwd = int(fwd_mask.sum())
        if n_fwd > 0:
            tot_z = np.clip(base_np[fwd_mask, 2] + delta_np[fwd_mask, 2], -1.0, 1.0)
            fwd_pass_rate = float(np.mean(tot_z >= min_forward_z))
            min_tot_z = float(tot_z.min())
        else:
            fwd_pass_rate = 1.0
            min_tot_z = 0.0

        n_ret = 0
        ret_pass_rate = 1.0
        max_ret_z = -0.05
        if ret_lats:
            rl = torch.from_numpy(np.concatenate(ret_lats, axis=0)).to(self.device)
            rb = torch.from_numpy(np.concatenate(ret_bases, axis=0)).to(self.device)
            rd, _ = deploy_actor(rl, rb, deterministic=True)
            rd_np = rd.detach().cpu().numpy()
            rb_np = np.concatenate(ret_bases, axis=0)
            rtot_z = np.clip(rb_np[:, 2] + rd_np[:, 2], -1.0, 1.0)
            n_ret = len(rtot_z)
            ret_pass_rate = float(np.mean(rtot_z <= max_retreat_total_z))
            max_ret_z = float(rtot_z.max())

        n_mouth = 0
        mouth_mean_dz = 0.0
        mouth_rev_rate = 0.0
        if mouth_lats:
            ml = torch.from_numpy(np.concatenate(mouth_lats, axis=0)).to(self.device)
            mb = torch.from_numpy(np.concatenate(mouth_bases, axis=0)).to(self.device)
            md, _ = deploy_actor(ml, mb, deterministic=True)
            md_np = md.detach().cpu().numpy()
            mb_np = np.concatenate(mouth_bases, axis=0)
            mtot_z = np.clip(mb_np[:, 2] + md_np[:, 2], -1.0, 1.0)
            n_mouth = len(mtot_z)
            mouth_mean_dz = float(md_np[:, 2].mean())
            mouth_rev_rate = float(np.mean(mtot_z < 0.0))

        n_latch = 0
        latch_mean_dz = 0.0
        latch_rev_rate = 0.0
        if latch_lats:
            ll = torch.from_numpy(np.concatenate(latch_lats, axis=0)).to(self.device)
            lb = torch.from_numpy(np.concatenate(latch_bases, axis=0)).to(self.device)
            ld, _ = deploy_actor(ll, lb, deterministic=True)
            ld_np = ld.detach().cpu().numpy()
            lb_np = np.concatenate(latch_bases, axis=0)
            ltot_z = np.clip(lb_np[:, 2] + ld_np[:, 2], -1.0, 1.0)
            n_latch = len(ltot_z)
            latch_mean_dz = float(ld_np[:, 2].mean())
            latch_rev_rate = float(np.mean(ltot_z < 0.0))

        n_fast = 0
        fast_mean_dz = 0.0
        fast_p95_dz = 0.0
        if fast_lats:
            fl = torch.from_numpy(np.concatenate(fast_lats, axis=0)).to(self.device)
            fb = torch.from_numpy(np.concatenate(fast_bases, axis=0)).to(self.device)
            fd, _ = deploy_actor(fl, fb, deterministic=True)
            fd_np = fd.detach().cpu().numpy()
            n_fast = len(fd_np)
            fast_mean_dz = float(fd_np[:, 2].mean())
            fast_p95_dz = float(np.percentile(fd_np[:, 2], 95))

        reasons = []
        if mean_l2 > max_mean_residual_l2:
            reasons.append(f'mean_residual_l2={mean_l2:.3f}>{max_mean_residual_l2:.3f}')
        if mean_dz < min_mean_delta_z:
            reasons.append(f'mean_delta_z={mean_dz:+.3f}<{min_mean_delta_z:+.3f}')
        if max_abs_dxy > max_abs_mean_delta_xy:
            reasons.append(f'max_abs_mean_delta_xy={max_abs_dxy:.3f}>{max_abs_mean_delta_xy:.3f}')
        if abs_dwz > max_abs_mean_delta_wz:
            reasons.append(f'abs_mean_delta_wz={abs_dwz:.3f}>{max_abs_mean_delta_wz:.3f}')
        if n_fwd > 0 and fwd_pass_rate < min_forward_pass_rate:
            reasons.append(f'forward_pass_rate={fwd_pass_rate:.3f}<{min_forward_pass_rate:.3f} (min_z={min_tot_z:+.3f})')
        if n_ret > 0 and ret_pass_rate < min_retreat_pass_rate:
            reasons.append(f'retreat_pass_rate={ret_pass_rate:.3f}<{min_retreat_pass_rate:.3f} (max_z={max_ret_z:+.3f})')
        if self.cfg.demo_bc_no_brake_z and n_mouth >= 8:
            if mouth_mean_dz < float(self.cfg.mouth_audit_min_delta_z):
                reasons.append(f'mouth_mean_delta_z={mouth_mean_dz:+.4f}<{self.cfg.mouth_audit_min_delta_z:+.4f}')
            if mouth_rev_rate > float(self.cfg.mouth_audit_max_rev_rate):
                reasons.append(f'mouth_rev_rate={mouth_rev_rate:.3f}>{self.cfg.mouth_audit_max_rev_rate:.3f}')
        if (self.cfg.demo_bc_no_brake_z or self.cfg.latch_preserve_max_n > 0) and n_latch >= 8:
            if latch_mean_dz < float(self.cfg.latch_audit_min_delta_z):
                reasons.append(f'latch_mean_delta_z={latch_mean_dz:+.4f}<{self.cfg.latch_audit_min_delta_z:+.4f}')
            if latch_rev_rate > float(self.cfg.latch_audit_max_rev_rate):
                reasons.append(f'latch_rev_rate={latch_rev_rate:.3f}>{self.cfg.latch_audit_max_rev_rate:.3f}')
        if (self.cfg.demo_bc_no_brake_z or self.cfg.forward_speed_cap_dz > 0) and n_fast >= 8:
            if fast_mean_dz > float(self.cfg.fast_audit_max_mean_delta_z):
                reasons.append(f'fast_mean_delta_z={fast_mean_dz:+.4f}>{self.cfg.fast_audit_max_mean_delta_z:+.4f}')
            if fast_p95_dz > float(self.cfg.fast_audit_max_p95_delta_z):
                reasons.append(f'fast_p95_delta_z={fast_p95_dz:+.4f}>{self.cfg.fast_audit_max_p95_delta_z:+.4f}')
        if self.anchor_actor is not None and self.cfg.anchor_audit_max_l2 > 0:
            if anchor_drift_l2 > float(self.cfg.anchor_audit_max_l2):
                reasons.append(f'anchor_drift_l2={anchor_drift_l2:.4f}>{self.cfg.anchor_audit_max_l2:.4f}')
        return dict(
            passed=len(reasons) == 0,
            reason='ok' if not reasons else '; '.join(reasons),
            n_samples=n,
            mean_residual_l2=round(mean_l2, 4),
            p95_residual_l2=round(p95_l2, 4),
            mean_delta_z=round(mean_dz, 4),
            mean_delta=np.round(delta_np.mean(axis=0), 4).tolist(),
            forward_pass_rate=round(fwd_pass_rate, 4),
            min_forward_total_z=round(min_tot_z, 4),
            n_forward=n_fwd,
            retreat_pass_rate=round(ret_pass_rate, 4),
            max_retreat_total_z=round(max_ret_z, 4),
            n_retreat=n_ret,
            mouth_mean_delta_z=round(mouth_mean_dz, 4),
            mouth_rev_rate=round(mouth_rev_rate, 4),
            n_mouth=n_mouth,
            latch_mean_delta_z=round(latch_mean_dz, 4),
            latch_rev_rate=round(latch_rev_rate, 4),
            n_latch=n_latch,
            fast_mean_delta_z=round(fast_mean_dz, 4),
            fast_p95_delta_z=round(fast_p95_dz, 4),
            n_fast=n_fast,
            anchor_drift_l2=round(anchor_drift_l2, 4),
        )

    def export_actor_snapshot(self, output_dir, *, write_index: bool = True) -> dict:
        """Atomically save a standalone StereoSpatial+Residual checkpoint & lineage hot-reload index."""
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        # Compose full StereoSpatial state dict = frozen base + live/EMA residual_head
        state = {k: v.clone() for k, v in self.base_pack['model'].items() if not k.startswith('residual_head.')}
        for k, v in self._deploy_actor().state_dict().items():
            state['residual_head.' + k] = v.detach().cpu().clone()

        arch_cfg = dict(self.base_pack['arch_config'])
        arch_cfg['with_residual'] = True
        arch_cfg['residual_scale'] = list(self.cfg.residual_scale)
        arch_cfg['residual_hidden_dim'] = int(self.cfg.hidden_dim)
        arch_cfg['residual_log_std_max'] = float(self.cfg.log_std_max)

        contract = dict(self.base_pack['contract'])
        contract['role'] = 'stereo_spatial_residual_rl'

        ckpt_name = f'residual_actor_{self.updates:08d}.pt'
        ckpt_path = out_dir / ckpt_name
        pack = dict(
            schema=SCHEMA,
            architecture=self.base_architecture,
            arch_config=arch_cfg,
            contract=contract,
            model=state,
            base_checkpoint_sha256=self.base_checkpoint_sha256,
            learner_updates=self.updates,
            actor_updates=self.actor_updates,
            rlpd_config=asdict(self.cfg),
            demo_size=len(self.demo_pool),
            online_size=len(self.online_pool),
        )
        tmp = ckpt_path.with_suffix('.pt.pending')
        torch.save(pack, tmp)
        os.replace(tmp, ckpt_path)
        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        index = dict(
            schema=RESIDUAL_INDEX_SCHEMA,
            path=ckpt_name,
            sha256=sha,
            base_checkpoint_sha256=self.base_checkpoint_sha256,
            profile_sha256=contract['profile_sha256'],
            timing_sha256=contract['timing_sha256'],
            action_scale=contract['action_scale'],
            learner_updates=self.updates,
            actor_updates=self.actor_updates,
            demo_size=len(self.demo_pool),
            online_size=len(self.online_pool),
        )
        if write_index:
            idx_path = out_dir / 'latest_actor.json'
            idx_tmp = idx_path.with_suffix('.json.pending')
            idx_tmp.write_text(json.dumps(index, indent=2) + '\n')
            os.replace(idx_tmp, idx_path)
        return dict(checkpoint=str(ckpt_path), index=index)


def validate_stereo_descendant(index_path, expected_base_sha256: str, expected_profile_sha256: str,
                               expected_timing_sha256: str, expected_action_scale: list, *, allowed: bool):
    """Strictly verify a hot-reloaded Residual RLPD actor snapshot before loading in actor.py."""
    if not allowed:
        raise ValueError('online residual descendant loading is not qualified')
    index_path = Path(index_path).resolve()
    d = json.loads(index_path.read_text())
    if d.get('schema') != RESIDUAL_INDEX_SCHEMA:
        raise ValueError('wrong stereo residual actor index schema')
    if (d.get('base_checkpoint_sha256') != expected_base_sha256
            or d.get('profile_sha256') != expected_profile_sha256
            or d.get('timing_sha256') != expected_timing_sha256
            or d.get('action_scale') != expected_action_scale):
        raise ValueError('stereo residual descendant contract/lineage mismatch')
    path = (index_path.parent / d['path']).resolve()
    if index_path.parent not in path.parents:
        raise ValueError('stereo residual actor path escapes learner directory')
    if hashlib.sha256(path.read_bytes()).hexdigest() != d.get('sha256'):
        raise ValueError('stereo residual actor sha256 mismatch')
    return path, d
