"""Read-only companion dashboard for StereoSpatial + Phase-2 Residual RLPD + Entity-2 v3 calibration.

Strictly read-only (HTTP GET only; zero ROS, zero robot SDK, zero motion controls).
Displays:
  1. Per-checkpoint-SHA acceptance metrics (autonomous seated vs takeover vs failure vs manual).
  2. Per-episode smoothness & posture telemetry from measured T_B_A & 100Hz wrench_a:
     measured dZ (mm), total rotation delta (deg), seating |F_xy| (N), peak |Tau| (N*m), tail ry.
  3. Phase-2 Residual RLPD live GPU training curves (Q_mean, critic_loss, residual_l2, buffers).
  4. Latest Entity-2 three-view calibration audit metrics & review overlays (wrist/left/right).
"""
import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from urllib.parse import unquote, urlparse

import numpy as np
from scipy.spatial.transform import Rotation


def _read_json_safe(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _role_heartbeat(directory: Path | None, now: float, stale_s: float = 8.0) -> dict:
    if directory is None:
        return dict(state='UNCONFIGURED', age_s=None, data={})
    st_path = directory / 'status.json'
    if not st_path.is_file():
        return dict(state='WAITING', age_s=None, data={})
    data = _read_json_safe(st_path)
    if not isinstance(data, dict):
        return dict(state='ERROR', age_s=None, data={})
    age = max(0.0, now - st_path.stat().st_mtime)
    if data.get('failure'):
        state = 'FAILED'
    elif data.get('closed'):
        state = 'CLOSED'
    elif age > stale_s:
        state = 'STALE'
    else:
        state = 'LIVE'
    return dict(state=state, age_s=round(age, 1), data=data)


def compute_episode_smoothness(ep_dir: Path) -> dict:
    """Compute measured geometric displacement, rotation delta, seating wrench & tail action stats."""
    summary = _read_json_safe(ep_dir / 'summary.json') or {}
    ep_id = str(summary.get('id') or ep_dir.name)
    outcome = str(summary.get('outcome') or 'unknown')
    row = dict(
        id=ep_id,
        run=ep_dir.parent.parent.name,
        outcome=outcome,
        transitions=int(summary.get('transitions') or 0),
        valid_transitions=int(summary.get('valid_transitions') or 0),
        exported=bool(summary.get('rl_episode_exported', False)),
        has_native=bool((ep_dir / 'native_episode.npz').is_file()),
        mtime=ep_dir.stat().st_mtime,
    )

    npz_path = ep_dir / 'episode.npz'
    if not npz_path.is_file():
        npz_path = ep_dir / 'recorded_frames.npz'
    audit_path = ep_dir / 'observation_audit.json'

    meta = {}
    acts = None
    st = None
    sm = None
    if npz_path.is_file():
        try:
            with np.load(npz_path, allow_pickle=True) as z:
                if 'metadata' in z.files:
                    meta = json.loads(str(z['metadata']))
                if 'actions' in z.files:
                    acts = np.asarray(z['actions'], dtype=np.float32)
                if 'observation_state' in z.files:
                    st = np.asarray(z['observation_state'], dtype=np.float32)
                    sm = np.asarray(z['observation_state_mask'], dtype=bool)
        except Exception:
            pass

    stamps = meta.get('timestamps_ns') or []
    start_ns = int(stamps[0]) if stamps else int(ep_dir.stat().st_mtime_ns)
    duration_s = round((stamps[-1] - stamps[0]) / 1e9, 2) if len(stamps) > 1 else round(row['transitions'] * 0.1, 2)
    source = str(meta.get('source') or 'unknown')
    human_intervened = bool(meta.get('human_intervened', False))
    takeovers = int(meta.get('takeovers') or 0)
    ckpt_sha = str(meta.get('policy_checkpoint_sha256') or 'manual_or_unknown')
    if source == 'human_demo':
        category = 'manual_success' if outcome == 'success' else 'manual_failure'
    elif outcome == 'success' and not human_intervened and takeovers == 0:
        category = 'autonomous_success'
    elif outcome == 'success':
        category = 'assisted_success'
    else:
        category = 'failure'

    row.update(
        start_ns=start_ns,
        duration_s=duration_s,
        source=source,
        category=category,
        human_intervened=human_intervened,
        takeovers=takeovers,
        grasp_version=meta.get('grasp_version'),
        policy_version=meta.get('policy_version'),
        checkpoint_sha256=ckpt_sha,
        checkpoint_short=ckpt_sha[:8] if ckpt_sha else '-',
    )

    # Measured geometry from observation_audit.json T_B_A (never command integrals!)
    dz_mm = None
    rot_total_deg = None
    rot_vec_deg = None
    seat_mask = None
    if audit_path.is_file():
        try:
            audits = json.loads(audit_path.read_text())
            if isinstance(audits, list) and len(audits) >= 2 and 'T_B_A' in audits[0]:
                Ts = np.asarray([a['T_B_A'] for a in audits], dtype=np.float64)
                rel = np.einsum('ij,njk->nik', np.linalg.inv(Ts[0]), Ts)
                dxyz_mm = rel[:, :3, 3] * 1000.0
                dz_mm = float(dxyz_mm[-1, 2])
                rv_end = np.degrees(Rotation.from_matrix(rel[-1, :3, :3]).as_rotvec())
                rot_total_deg = float(np.linalg.norm(rv_end))
                rot_vec_deg = [round(float(x), 2) for x in rv_end]
                seat_mask = dxyz_mm[:, 2] >= (dz_mm - 40.0)
        except Exception:
            pass

    seat_fxy_med = None
    seat_tau_max = None
    seat_tau_med = None
    tail_ry_mean = None
    if st is not None and sm is not None and len(st) >= 2:
        w = st[:, :, :6]
        wm = sm[:, :, :6].all(axis=-1)
        w_tick = np.zeros((len(st), 6), dtype=np.float64)
        valid_ticks = np.zeros(len(st), dtype=bool)
        for i in range(len(st)):
            if wm[i].any():
                w_tick[i] = w[i, wm[i]].mean(axis=0)
                valid_ticks[i] = True
        if seat_mask is not None and len(seat_mask) == len(st) and (seat_mask & valid_ticks).any():
            sel = seat_mask & valid_ticks
        else:
            tail_n = max(1, len(st) // 2)
            sel = np.zeros(len(st), dtype=bool)
            sel[-tail_n:] = True
            sel &= valid_ticks
        if sel.any():
            fxy = np.linalg.norm(w_tick[sel, :2], axis=-1)
            tau = np.linalg.norm(w_tick[sel, 3:6], axis=-1)
            seat_fxy_med = round(float(np.median(fxy)), 2)
            seat_tau_med = round(float(np.median(tau)), 2)
            seat_tau_max = round(float(np.max(tau)), 2)

    if acts is not None and len(acts) >= 1:
        tail = acts[-min(20, len(acts)):]
        tail_ry_mean = round(float(tail[:, 4].mean()), 3)

    # Intuitive smoothness grade (informational only; never drives robot control)
    if category != 'autonomous_success' and category != 'assisted_success':
        grade = '未成功'
    elif rot_total_deg is not None and rot_total_deg <= 2.3 and (seat_tau_max is None or seat_tau_max <= 1.2):
        grade = '笔直丝滑'
    elif rot_total_deg is not None and rot_total_deg <= 3.6 and (seat_tau_max is None or seat_tau_max <= 1.8):
        grade = '轻微偏转'
    else:
        grade = '偏歪/别劲'

    row.update(
        dz_mm=round(dz_mm, 1) if dz_mm is not None and math.isfinite(dz_mm) else None,
        rot_total_deg=round(rot_total_deg, 2) if rot_total_deg is not None and math.isfinite(rot_total_deg) else None,
        rot_vec_deg=rot_vec_deg,
        seat_fxy_med_n=seat_fxy_med,
        seat_tau_med_nm=seat_tau_med,
        seat_tau_max_nm=seat_tau_max,
        tail_ry_mean=tail_ry_mean,
        smoothness_grade=grade,
    )
    return row


class CompanionAggregator:
    """Thread-safe, mtime-cached read-only snapshot builder."""

    def __init__(self, run_dirs: list[Path], *, worker_dir: Path | None = None, actor_dir: Path | None = None):
        self.run_dirs = [Path(r).resolve() for r in run_dirs]
        self.worker_dir = Path(worker_dir).resolve() if worker_dir else None
        self.actor_dir = Path(actor_dir).resolve() if actor_dir else None
        self._lock = threading.Lock()
        self._ep_cache: dict[str, tuple[tuple, dict]] = {}

    def _scan_episodes(self) -> list[dict]:
        rows = []
        seen = set()
        for rdir in self.run_dirs:
            ep_root = rdir / 'episodes'
            if not ep_root.is_dir():
                continue
            for s_path in sorted(ep_root.glob('*/summary.json')):
                ep_dir = s_path.parent
                ep_npz = ep_dir / 'episode.npz'
                nat_npz = ep_dir / 'native_episode.npz'
                key = (
                    s_path.stat().st_mtime_ns,
                    ep_npz.stat().st_mtime_ns if ep_npz.exists() else 0,
                    nat_npz.stat().st_mtime_ns if nat_npz.exists() else 0,
                )
                cached = self._ep_cache.get(str(ep_dir))
                if cached and cached[0] == key:
                    row = cached[1]
                else:
                    row = compute_episode_smoothness(ep_dir)
                    self._ep_cache[str(ep_dir)] = (key, row)
                if row['id'] not in seen:
                    seen.add(row['id'])
                    rows.append(row)
        rows.sort(key=lambda r: r['start_ns'])
        return rows

    def _latest_calibrations(self, limit: int = 8) -> list[dict]:
        cals = []
        for r_idx, rdir in enumerate(self.run_dirs):
            c_root = rdir / 'calibration'
            if not c_root.is_dir():
                continue
            for d in c_root.iterdir():
                rj = d / 'result' / 'result.json'
                if not rj.is_file():
                    continue
                cals.append((rj.stat().st_mtime, r_idx, rdir.name, d, rj))
        cals.sort(key=lambda x: x[0], reverse=True)
        out = []
        for mtime, r_idx, rname, d, rj in cals[:limit]:
            doc = _read_json_safe(rj) or {}
            imgs = {}
            for view in ('wrist', 'left', 'right'):
                fname = f'review_{view}.jpg'
                if (d / 'result' / fname).is_file():
                    imgs[view] = f'/api/calib/{r_idx}/{d.name}/{fname}'
            out.append(dict(
                id=d.name,
                short_id=d.name[:8],
                run=rname,
                mtime=mtime,
                quality_passed=bool(doc.get('quality_passed')),
                reason=doc.get('reason', ''),
                method=doc.get('method', ''),
                elapsed_seconds=round(float(doc.get('elapsed_seconds', 0.0)), 2) if doc.get('elapsed_seconds') is not None else None,
                marker_rms_px={k: round(float(v), 2) for k, v in (doc.get('marker_rms_px') or {}).items()},
                body_rms_px={k: round(float(v), 2) for k, v in (doc.get('body_rms_px') or {}).items()},
                wrist_outer_audit_px={k: round(float(v), 2) for k, v in (doc.get('wrist_outer_audit_px') or {}).items()},
                review_images=imgs,
            ))
        return out

    def overview(self) -> dict:
        with self._lock:
            now = time.time()
            episodes = self._scan_episodes()
            # Group strictly by checkpoint_sha256 (never mix different weights!)
            by_ckpt = defaultdict(lambda: dict(
                checkpoint_sha256='',
                checkpoint_short='',
                policy_eval_total=0,
                autonomous_success=0,
                assisted_success=0,
                failure=0,
                manual_success=0,
                manual_failure=0,
                rot_degs=[],
                tau_maxs=[],
            ))
            for ep in episodes:
                sha = ep['checkpoint_sha256']
                g = by_ckpt[sha]
                g['checkpoint_sha256'] = sha
                g['checkpoint_short'] = ep['checkpoint_short']
                cat = ep['category']
                if cat in ('autonomous_success', 'assisted_success', 'failure'):
                    g['policy_eval_total'] += 1
                    g[cat] += 1
                    if ep['rot_total_deg'] is not None:
                        g['rot_degs'].append(ep['rot_total_deg'])
                    if ep['seat_tau_max_nm'] is not None:
                        g['tau_maxs'].append(ep['seat_tau_max_nm'])
                elif cat in ('manual_success', 'manual_failure'):
                    g[cat] += 1

            weight_summaries = []
            for sha, g in by_ckpt.items():
                tot = g['policy_eval_total']
                weight_summaries.append(dict(
                    checkpoint_sha256=sha,
                    checkpoint_short=g['checkpoint_short'],
                    policy_eval_total=tot,
                    autonomous_success=g['autonomous_success'],
                    assisted_success=g['assisted_success'],
                    failure=g['failure'],
                    autonomous_rate=round(g['autonomous_success'] / tot, 4) if tot else None,
                    manual_success=g['manual_success'],
                    manual_failure=g['manual_failure'],
                    median_rot_deg=round(float(np.median(g['rot_degs'])), 2) if g['rot_degs'] else None,
                    median_tau_max_nm=round(float(np.median(g['tau_maxs'])), 2) if g['tau_maxs'] else None,
                ))
            weight_summaries.sort(key=lambda x: (-x['policy_eval_total'], x['checkpoint_short']))

            primary_run = self.run_dirs[0] if self.run_dirs else None
            observer = _role_heartbeat(primary_run, now)
            actor = _role_heartbeat(self.actor_dir, now)
            worker = _role_heartbeat(self.worker_dir, now)
            latest_index = _read_json_safe(self.worker_dir / 'latest_actor.json') if self.worker_dir else None

            return dict(
                schema='omi-a-companion-overview-v1',
                now=now,
                read_only=True,
                run_dirs=[str(r) for r in self.run_dirs],
                observer=dict(state=observer['state'], age_s=observer['age_s'],
                              ready=observer['data'].get('ready'),
                              ready_reason=observer['data'].get('ready_reason'),
                              grasp_version=(observer['data'].get('force_sample') or {}).get('grasp_version')),
                actor=dict(state=actor['state'], age_s=actor['age_s'],
                           role=actor['data'].get('role'),
                           loaded_policy_version=actor['data'].get('loaded_policy_version'),
                           loaded_actor_updates=actor['data'].get('loaded_actor_updates')),
                worker=dict(state=worker['state'], age_s=worker['age_s'],
                            learner_updates=worker['data'].get('learner_updates'),
                            actor_updates=worker['data'].get('actor_updates'),
                            actor_warmup_remaining=worker['data'].get('actor_warmup_remaining'),
                            demo_size=worker['data'].get('demo_size'),
                            online_size=worker['data'].get('online_size'),
                            admitted_count=worker['data'].get('admitted_count'),
                            metrics=worker['data'].get('metrics') or {},
                            metrics_history=worker['data'].get('metrics_history') or [],
                            latest_index=latest_index),
                weight_summaries=weight_summaries,
                episodes=episodes,
                calibrations=self._latest_calibrations(limit=8),
            )

    def resolve_calib_image(self, run_idx: int, cid: str, fname: str) -> Path | None:
        if not (0 <= run_idx < len(self.run_dirs)):
            return None
        if '/' in cid or '\\' in cid or '..' in cid or '/' in fname or '\\' in fname or '..' in fname:
            return None
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            return None
        base = (self.run_dirs[run_idx] / 'calibration' / cid / 'result').resolve()
        target = (base / fname).resolve()
        if base not in target.parents or not target.is_file():
            return None
        return target


DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>OMI 光模块自主插入 · 只读伴随看板 (Phase 2)</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e;
          --ok:#3fb950; --warn:#d29922; --bad:#f85149; --accent:#58a6ff; --purple:#bc8cff; }
  * { box-sizing:border-box; }
  body { margin:0; padding:16px 20px; background:var(--bg); color:var(--fg); font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  header { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:14px; border-bottom:1px solid var(--border); padding-bottom:10px; }
  h1 { margin:0; font-size:18px; letter-spacing:0.3px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--border); }
  .b-ok { background:rgba(63,185,80,.15); color:var(--ok); border-color:rgba(63,185,80,.4); }
  .b-warn { background:rgba(210,153,34,.15); color:var(--warn); border-color:rgba(210,153,34,.4); }
  .b-bad { background:rgba(248,81,73,.15); color:var(--bad); border-color:rgba(248,81,73,.4); }
  .b-muted { background:rgba(139,148,158,.12); color:var(--muted); }
  .grid { display:grid; grid-template-columns:repeat(12,1fr); gap:12px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
  .card h2 { margin:0 0 8px 0; font-size:13px; color:var(--accent); text-transform:uppercase; letter-spacing:0.5px; display:flex; justify-content:space-between; }
  .span-4 { grid-column:span 4; } .span-6 { grid-column:span 6; } .span-8 { grid-column:span 8; } .span-12 { grid-column:span 12; }
  @media (max-width:1050px) { .span-4,.span-6,.span-8 { grid-column:span 12; } }
  .kpi-row { display:flex; gap:14px; flex-wrap:wrap; }
  .kpi { flex:1; min-width:110px; background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .kpi .lbl { font-size:11px; color:var(--muted); }
  .kpi .val { font-size:20px; font-weight:700; margin-top:2px; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid #21262d; white-space:nowrap; }
  th { color:var(--muted); font-weight:600; }
  tr:hover td { background:rgba(88,166,255,.06); }
  .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .svg-box { width:100%; height:135px; background:#0d1117; border:1px solid var(--border); border-radius:8px; }
  .cal-imgs { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }
  .cal-imgs img { height:130px; border-radius:6px; border:1px solid var(--border); background:#000; }
  .muted { color:var(--muted); }
</style>
</head>
<body>
<header>
  <div>
    <h1>OMI 六轴光模块自主插入 · 只读伴随看板</h1>
    <div class="muted" id="subtitle">正在连接本地只读服务...</div>
  </div>
  <div id="status-pills" style="display:flex;gap:8px;flex-wrap:wrap;"></div>
</header>

<div class="grid">
  <div class="card span-6">
    <h2>按权重分列严格验收统计 <span class="muted">不混算不同权重</span></h2>
    <table id="weights-table"><thead><tr><th>权重 SHA</th><th>全程自主到底</th><th>接管到底</th><th>失败</th><th>纯人工</th><th>中位偏转°</th><th>中位峰力矩Nm</th></tr></thead><tbody></tbody></table>
  </div>

  <div class="card span-6">
    <h2>Phase 2 在线 Residual RLPD (4090) <span id="worker-badge" class="badge b-muted">-</span></h2>
    <div class="kpi-row" id="rl-kpis"></div>
    <div style="margin-top:8px;"><svg class="svg-box" id="rl-chart" viewBox="0 0 520 135"></svg></div>
  </div>

  <div class="card span-6">
    <h2>逐回合顺滑度趋势 · 姿态偏转 Δrot (°) <span class="muted">越低越直</span></h2>
    <svg class="svg-box" id="rot-chart" viewBox="0 0 520 135"></svg>
  </div>

  <div class="card span-6">
    <h2>逐回合顺滑度趋势 · 入槽峰力矩 |Tau| (N·m) <span class="muted">越低越柔顺</span></h2>
    <svg class="svg-box" id="tau-chart" viewBox="0 0 520 135"></svg>
  </div>

  <div class="card span-12">
    <h2>最新实体 2 三视角标定复核 <span class="muted" id="cal-summary">-</span></h2>
    <div id="cal-box"></div>
  </div>

  <div class="card span-12">
    <h2>回合明细（实测 T_B_A 位移与 100 Hz 接触力矩）<span class="muted" id="ep-count"></span></h2>
    <div style="overflow-x:auto;">
      <table id="ep-table"><thead><tr>
        <th>#</th><th>回合 ID</th><th>权重</th><th>分类</th><th>顺滑评级</th><th>gV</th><th>耗时(s)</th>
        <th>实测dZ(mm)</th><th>总偏转(°)</th><th>dRPY(°)</th><th>入槽|Fxy|(N)</th><th>入槽峰|Tau|(Nm)</th><th>尾2s ry</th><th>原生包</th>
      </tr></thead><tbody></tbody></table>
    </div>
  </div>
</div>

<script>
const $ = s => document.querySelector(s);
function pill(lbl, state) {
  const cls = state==='LIVE'?'b-ok':(state==='CLOSED'||state==='WAITING'||state==='UNCONFIGURED')?'b-muted':'b-bad';
  return `<span class="badge ${cls}">${lbl}: ${state}</span>`;
}
function gradeBadge(g) {
  const cls = g==='笔直丝滑'?'b-ok':g==='轻微偏转'?'b-warn':'b-bad';
  return `<span class="badge ${cls}">${g}</span>`;
}
function drawLineChart(svgEl, pts, color, unit, yMinFix=null) {
  if (!pts.length) { svgEl.innerHTML = `<text x="260" y="72" text-anchor="middle" fill="#8b949e" font-size="12">等待数据...</text>`; return; }
  const W=520, H=135, padL=44, padR=14, padT=14, padB=22;
  const ys = pts.map(p=>p.y);
  let yMin = yMinFix!==null ? Math.min(yMinFix, ...ys) : Math.min(...ys);
  let yMax = Math.max(...ys);
  if (Math.abs(yMax-yMin) < 1e-6) { yMax += 1; yMin -= 1; }
  const sx = i => pts.length===1 ? (padL+W-padR)/2 : padL + i*(W-padL-padR)/(pts.length-1);
  const sy = y => H-padB - (y-yMin)/(yMax-yMin)*(H-padT-padB);
  const d = pts.map((p,i)=>`${i?'L':'M'}${sx(i).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
  const dots = pts.map((p,i)=>`<circle cx="${sx(i).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.2" fill="${color}"><title>${p.lbl}: ${p.y}${unit}</title></circle>`).join('');
  svgEl.innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="#30363d"/>
    <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="#30363d"/>
    <text x="${padL-6}" y="${padT+8}" text-anchor="end" fill="#8b949e" font-size="10">${yMax.toFixed(2)}${unit}</text>
    <text x="${padL-6}" y="${H-padB}" text-anchor="end" fill="#8b949e" font-size="10">${yMin.toFixed(2)}${unit}</text>
    <path d="${d}" fill="none" stroke="${color}" stroke-width="2.2"/>
    ${dots}
    <text x="${W-padR}" y="${padT+8}" text-anchor="end" fill="${color}" font-size="11">最新: ${pts[pts.length-1].y}${unit}</text>
  `;
}

async function poll() {
  try {
    const r = await fetch('/api/overview', {cache:'no-store'});
    if (!r.ok) return;
    const d = await r.json();
    $('#subtitle').textContent = `只读模式 · 监控目录: ${d.run_dirs.join(' , ')} · 刷新于 ${new Date(d.now*1000).toLocaleTimeString()}`;
    $('#status-pills').innerHTML =
      `<span class="badge b-ok">READ-ONLY</span>` +
      pill('Observer', d.observer.state) +
      pill('Actor', d.actor.state) +
      pill('RLPD Worker', d.worker.state) +
      (d.observer.grasp_version!=null ? `<span class="badge b-muted">gV=${d.observer.grasp_version}</span>` : '');

    // Weights table
    $('#weights-table tbody').innerHTML = d.weight_summaries.map(w => `<tr>
      <td class="mono">${w.checkpoint_short}</td>
      <td><b>${w.autonomous_success}/${w.policy_eval_total}</b> ${w.autonomous_rate!=null?`(${(w.autonomous_rate*100).toFixed(1)}%)`:''}</td>
      <td>${w.assisted_success}</td>
      <td>${w.failure}</td>
      <td>${w.manual_success}</td>
      <td>${w.median_rot_deg ?? '-'}</td>
      <td>${w.median_tau_max_nm ?? '-'}</td>
    </tr>`).join('') || '<tr><td colspan="7" class="muted">暂无回合</td></tr>';

    // Worker KPIs
    const wk = d.worker;
    $('#worker-badge').textContent = wk.state;
    $('#worker-badge').className = 'badge ' + (wk.state==='LIVE'?'b-ok':wk.state==='FAILED'?'b-bad':'b-muted');
    const pubUpd = wk.latest_index ? wk.latest_index.learner_updates : '-';
    const loadVer = d.actor.loaded_actor_updates ?? d.actor.loaded_policy_version ?? '-';
    $('#rl-kpis').innerHTML = `
      <div class="kpi"><div class="lbl">Critic / Actor 更新</div><div class="val">${wk.learner_updates ?? 0} / ${wk.actor_updates ?? 0}</div></div>
      <div class="kpi"><div class="lbl">Demo / Online 帧</div><div class="val">${wk.demo_size ?? 0} / ${wk.online_size ?? 0}</div></div>
      <div class="kpi"><div class="lbl">发布 / 已加载</div><div class="val">${pubUpd} / ${loadVer}</div></div>
      <div class="kpi"><div class="lbl">残差 L2 / Q均值</div><div class="val">${wk.metrics.residual_l2!=null?Number(wk.metrics.residual_l2).toFixed(3):'-'} / ${wk.metrics.q_mean!=null?Number(wk.metrics.q_mean).toFixed(2):'-'}</div></div>
    `;
    const hist = wk.metrics_history || [];
    drawLineChart($('#rl-chart'), hist.map(p=>({y:Number(p.q_mean), lbl:'upd '+p.updates})), '#bc8cff', ' Q');

    // Episode charts & table
    const eps = d.episodes || [];
    $('#ep-count').textContent = `共 ${eps.length} 回合`;
    const rotPts = [], tauPts = [];
    eps.forEach((e, idx) => {
      if (e.rot_total_deg != null) rotPts.push({y:e.rot_total_deg, lbl:`#${idx+1} ${e.id.slice(0,8)}`});
      if (e.seat_tau_max_nm != null) tauPts.push({y:e.seat_tau_max_nm, lbl:`#${idx+1} ${e.id.slice(0,8)}`});
    });
    drawLineChart($('#rot-chart'), rotPts, '#58a6ff', '°', 0);
    drawLineChart($('#tau-chart'), tauPts, '#3fb950', 'Nm', 0);

    $('#ep-table tbody').innerHTML = eps.slice().reverse().map((e, revIdx) => {
      const n = eps.length - revIdx;
      return `<tr>
        <td>#${n}</td>
        <td class="mono">${e.id.slice(0,10)}</td>
        <td class="mono">${e.checkpoint_short}</td>
        <td>${e.category}</td>
        <td>${gradeBadge(e.smoothness_grade)}</td>
        <td>${e.grasp_version ?? '-'}</td>
        <td>${e.duration_s ?? '-'}</td>
        <td>${e.dz_mm ?? '-'}</td>
        <td><b>${e.rot_total_deg ?? '-'}</b></td>
        <td class="mono">${e.rot_vec_deg ? e.rot_vec_deg.join(',') : '-'}</td>
        <td>${e.seat_fxy_med_n ?? '-'}</td>
        <td><b>${e.seat_tau_max_nm ?? '-'}</b></td>
        <td class="mono">${e.tail_ry_mean ?? '-'}</td>
        <td>${e.has_native ? '<span class="badge b-ok">100Hz</span>' : '<span class="badge b-muted">legacy</span>'}</td>
      </tr>`;
    }).join('') || '<tr><td colspan="14" class="muted">等待第一条回合落盘...</td></tr>';

    // Latest calibration
    const cals = d.calibrations || [];
    if (!cals.length) {
      $('#cal-summary').textContent = '暂无标定记录';
      $('#cal-box').innerHTML = '<span class="muted">按实体 2 完成后此处将自动显示三视角贴合指标与绿线叠图。</span>';
    } else {
      const c = cals[0];
      $('#cal-summary').textContent = `最新: ${c.short_id} · ${c.method || 'legacy'} · 耗时 ${c.elapsed_seconds ?? '-'}s`;
      const aud = Object.entries(c.wrist_outer_audit_px||{}).map(([k,v])=>`${k}:${v}px`).join(' | ') || '未记录';
      const imgs = Object.entries(c.review_images||{}).map(([v,url])=>`<figure style="margin:0;"><img src="${url}" alt="${v}"/><figcaption class="muted" style="font-size:11px;text-align:center;">${v} (before | after)</figcaption></figure>`).join('');
      $('#cal-box').innerHTML = `
        <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
          <span class="badge ${c.quality_passed?'b-ok':'b-bad'}">${c.quality_passed?'PASS':'FAIL'}</span>
          <span>原因: <b>${c.reason}</b></span>
          <span class="mono">腕部外边审计: ${aud}</span>
          <span class="mono">marker_rms: ${JSON.stringify(c.marker_rms_px)}</span>
          <span class="mono">body_rms: ${JSON.stringify(c.body_rms_px)}</span>
        </div>
        <div class="cal-imgs">${imgs}</div>
      `;
    }
  } catch (e) {}
}
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


def make_handler(agg: CompanionAggregator):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: bytes, ctype: str):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == '/' or path == '/index.html':
                self._send(200, DASHBOARD_HTML.encode('utf-8'), 'text/html; charset=utf-8')
                return
            if path == '/api/overview':
                body = json.dumps(agg.overview(), ensure_ascii=False, allow_nan=False).encode('utf-8')
                self._send(200, body, 'application/json; charset=utf-8')
                return
            if path.startswith('/api/calib/'):
                parts = path[len('/api/calib/'):].split('/')
                if len(parts) == 3 and parts[0].isdigit():
                    img_p = agg.resolve_calib_image(int(parts[0]), parts[1], parts[2])
                    if img_p is not None:
                        ctype = 'image/png' if img_p.suffix.lower() == '.png' else 'image/jpeg'
                        self._send(200, img_p.read_bytes(), ctype)
                        return
            self.send_error(404, 'Not found')

        def do_POST(self):
            self.send_error(405, 'Read-only companion dashboard')

        def do_PUT(self):
            self.send_error(405, 'Read-only companion dashboard')

        def do_DELETE(self):
            self.send_error(405, 'Read-only companion dashboard')

        def log_message(self, *_):
            pass

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description='Read-only companion dashboard for A-insertion (zero ROS/SDK)')
    ap.add_argument('--run', type=Path, action='append', required=True, help='Run directory to observe (repeatable)')
    ap.add_argument('--worker', type=Path, help='Optional Phase-2 Residual RLPD worker output directory')
    ap.add_argument('--actor', type=Path, help='Optional actor output directory for loaded version status')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8792)
    args = ap.parse_args(argv)
    if not 1 <= args.port <= 65535:
        ap.error('invalid port')
    agg = CompanionAggregator(args.run, worker_dir=args.worker, actor_dir=args.actor)
    # Fail fast on startup if overview computation errors
    agg.overview()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(agg))
    print(f'A-INSERTION COMPANION DASHBOARD · READ-ONLY · http://{args.host}:{args.port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
