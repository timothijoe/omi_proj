"""Analyse a friction_protocol recording: is the fake force friction, gravity, or something else?

  python -m attention_insertion.tools.friction_analysis DIR [--contact-frame FILE] [--plot]
  python -m attention_insertion.tools.friction_analysis compare DIR_A DIR_B

Offline; reads DIR/sdk_feedback.jsonl and DIR/events.jsonl, writes DIR/analysis.json.
Each section answers one question of the test plan:
  T0  noise, rest chatter and drift
  fit friction (direction memory + viscous), measured vs reference-joint direction, cross-validated
  T1  same pose from opposite directions (friction) vs same direction at another pose (gravity)
  T2  motion start/stop spikes vs speed
  T3  payload gravity from both-side approaches (friction averaged out)
  T4  known hanging weights at A: magnitude, direction, torque at A
  INS real insertions: free-space zero before/after, contact while inserted, with friction parameters
      fitted on another recording (--friction), run exactly like the live pipeline (streaming)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..data.sdk_feedback_log import read_log
from ..geometry.corrected_fk import CorrectedArm
from ..geometry.frame_transforms import tcp_base_wrench_to_a
from ..geometry.joint_friction import (FRICTION_SCHEMA, FrictionCompensator, direction_series, fit_friction,
                                       friction_document, friction_torque, position_direction_series,
                                       reference_velocity, transition_mask)
from ..geometry.payload import GRAVITY, fit_payload, predicted_torque
from ..interfaces.sdk_feedback import load_contact_frame
from .friction_protocol import EVENTS_NAME

DEFAULT_CONTACT = Path(__file__).resolve().parents[1] / 'configs/contact_frame.assumed_module_head.json'
THRESHOLD_DPS = .3
RT_FRAME_MODULUS = 1_000_000
JACOBIAN_EVERY = 10
DEADBAND_DEG = .03   # 100 Hz feedback -> Jacobian at 10 Hz (pose changes slowly)


# ---------------------------------------------------------------- loading
def load(directory):
    records = [r for r in read_log(directory) if r['msg'].get('q_deg') is not None
               and r['msg'].get('ext_torque') is not None]
    if not records:
        raise SystemExit('no usable feedback in ' + str(directory))
    records.sort(key=lambda r: r['receive_ns'])
    frames = unwrap_frames([r['msg']['rt_frame'] for r in records])
    order = np.argsort(frames, kind='stable')
    records = [records[i] for i in order]
    msgs = [r['msg'] for r in records]
    arr = lambda key: np.array([m.get(key) for m in msgs], float)
    tools = {json.dumps(m.get('tool_xyzabc')) for m in msgs}
    if len(tools) != 1:
        raise SystemExit('receiver TCP changed during the recording: ' + str(tools))
    dynas = {json.dumps(((m.get('controller_tool') or {}).get('tool_dyna'))) for m in msgs} - {'null'}
    ns = np.array([r['receive_ns'] for r in records], np.int64)
    data = dict(ns=ns, t=(ns - ns[0]) / 1e9, q=arr('q_deg'), qd=arr('qd'), ext=arr('ext_torque'),
                ref=arr('reference_joint_deg'), tool_xyzabc=json.loads(tools.pop()), controller_tool_dyna=sorted(dynas))
    events = [json.loads(line) for line in open(Path(directory) / EVENTS_NAME, encoding='utf-8') if line.strip()]
    return data, events


def unwrap_frames(frames, modulus=RT_FRAME_MODULUS):
    """The controller's rt_frame counts at 1 kHz and wraps to 0 at 1e6 (every ~1000 s)."""
    frames = np.asarray(frames, np.int64)
    wraps = np.cumsum(np.r_[0, np.diff(frames) < -modulus // 2])
    return frames + wraps * modulus


def kinematics(data, arm):
    idx = np.arange(0, len(data['q']), JACOBIAN_EVERY)
    J = np.array([arm.jacobian(data['q'][i]) for i in idx])
    pinv = np.array([np.linalg.pinv(j.T) for j in J])    # (m, 6, 7)
    T = np.array([arm.tcp(data['q'][i]) for i in idx])
    nearest = np.minimum(np.round(np.arange(len(data['q'])) / JACOBIAN_EVERY).astype(int), len(idx) - 1)
    data['J'], data['pinv'], data['T'], data['nearest'] = J, pinv, T, nearest
    data['tau'] = data['ext']      # torque the friction sections work on; gravity is removed once T3 has a fit


def remove_gravity(data, fit):
    """Subtract the T3 payload prediction (no offsets) so friction is fitted on friction alone."""
    G, c = np.array(fit['G_base_n']), np.array(fit['com_tcp_m'])
    per = np.array([predicted_torque(J, T[:3, :3], G, c) for J, T in zip(data['J'], data['T'])])
    data['tau'] = data['ext'] - per[data['nearest']]


def wrench_tcp(data, tau):
    """(n, 6) TCP wrench in BASE axes from joint torques (n, 7)."""
    return np.einsum('nij,nj->ni', data['pinv'][data['nearest']], tau)


def window(data, event):
    return (data['ns'] >= event['start_ns']) & (data['ns'] <= event['end_ns'])


def holds(events, test, **match):
    return [e for e in events if e.get('test') == test and e.get('kind') == 'hold'
            and all(e.get(k) == v for k, v in match.items())]


def stats(values):
    v = np.asarray(values)
    return dict(p50=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max())) if len(v) else None


def fmt(s):
    return 'n/a' if s is None else f"p50 {s['p50']:.2f}  p95 {s['p95']:.2f}  max {s['max']:.2f}"


# ---------------------------------------------------------------- sections
def section_t0(data, events, out):
    ev = [e for e in events if e.get('test') == 'T0' and e.get('kind') == 'hold']
    if not ev:
        return
    m = window(data, ev[0])
    ext, t = data['ext'][m], data['t'][m]
    F = np.linalg.norm(wrench_tcp(data, data['ext'])[m][:, :3], axis=1)
    out['T0'] = dict(noise_nm=(np.std(np.diff(ext, axis=0), 0) / np.sqrt(2)).tolist(), ptp_nm=np.ptp(ext, 0).tolist(),
                     drift_nm_per_min=(np.polyfit(t - t[0], ext, 1)[0] * 60).tolist(),
                     force_tcp_n=dict(std=float(np.std(F)), ptp=float(np.ptp(F))))
    print('\n== T0 静止基线')
    print('  每关节噪声 N·m   ', np.round(out['T0']['noise_nm'], 3))
    print('  每关节峰峰值 N·m ', np.round(out['T0']['ptp_nm'], 3), '(含静止时的方波跳动)')
    print('  每关节漂移 N·m/分', np.round(out['T0']['drift_nm_per_min'], 3))
    print(f"  TCP 力大小: 标准差 {out['T0']['force_tcp_n']['std']:.2f} N, 峰峰值 {out['T0']['force_tcp_n']['ptp']:.2f} N")


def exclusion(data, events, spans):
    """Drop operator-excluded time spans (s from start): frames leave every fit, overlapping steps are removed."""
    data['excluded'] = np.zeros(len(data['t']), bool)
    for a, b in spans:
        data['excluded'] |= (data['t'] >= a) & (data['t'] <= b)
    keep = []
    for e in events:
        if 'start_ns' in e and data['excluded'][window(data, e)].any():
            print(f"排除: {e.get('test')} {e.get('label')} pose={e.get('pose')} axis={e.get('axis')}")
            continue
        keep.append(e)
    return keep


def warn_large_torque(data, events, limit_nm=3.):
    """Free-space joint torque far above friction usually means the arm touched something."""
    free = free_space_mask(data, events)
    big = free & (np.abs(data['ext']).max(1) > limit_nm)
    if big.any():
        idx = np.flatnonzero(big)
        print(f'警告：空载段有 {len(idx)} 帧关节力矩超过 {limit_nm} N·m（{data["t"][idx[0]]:.0f}-{data["t"][idx[-1]]:.0f} 秒），'
              f'像是碰到了东西；确认后可用 --exclude {data["t"][idx[0]] - 5:.0f}-{data["t"][idx[-1]] + 5:.0f} 排除')


def free_space_mask(data, events):
    loaded = data.get('excluded', np.zeros(len(data['t']), bool)).copy()
    for k in {e['trial'] for e in events if e.get('test') == 'INS' and 'start_ns' in e}:
        span = [e for e in events if e.get('test') == 'INS' and e.get('trial') == k and 'start_ns' in e
                and e['label'] in ('insert', 'inserted', 'extract')]
        if span:      # module in or near the socket
            loaded |= ((data['ns'] >= min(e['start_ns'] for e in span)) & (data['ns'] <= max(e['end_ns'] for e in span)))
    for e in events:
        if e.get('test') == 'T4':
            start = e.get('start_ns')
            if start is not None:
                loaded |= data['ns'] >= start     # from the first T4 window on, a string may hang on the module
                break
    return ~loaded


def section_fit(data, events, out):
    free = free_space_mask(data, events)
    directions = dict(position=position_direction_series(data['q'], DEADBAND_DEG),
                      measured=direction_series(data['qd'], THRESHOLD_DPS),
                      reference=direction_series(reference_velocity(data['t'], data['ref']), THRESHOLD_DPS))
    moving = np.abs(data['qd']).max(1) > THRESHOLD_DPS
    W_raw = wrench_tcp(data, data['tau'])
    gravity = data['tau'] is not data['ext']
    print('\n== 摩擦拟合（只用空载数据）：方向记忆 h·s + 粘滞 v·qd'
          + ('；已先扣除 T3 拟合的重力' if gravity else '；没有可用的重力拟合，大角度姿态变化会算进假力'))
    fits = {}
    # T1 span including the moves between its holds (the viscous term needs motion)
    t1_ev = [e for e in events if e.get('test') == 'T1' and 'start_ns' in e]
    t1 = np.zeros(len(free), bool)
    if t1_ev:
        t1 = (data['ns'] >= min(e['start_ns'] for e in t1_ev)) & (data['ns'] <= max(e['end_ns'] for e in t1_ev))
    for source, s in directions.items():
        trans = transition_mask(data['t'], s, moving)
        params = fit_friction(s, data['qd'], data['tau'], free)
        comp = data['tau'] - friction_torque(params, s, data['qd'])
        W = wrench_tcp(data, comp)
        # tare: subtract the free-space median so only variation counts
        base_raw, base = np.median(W_raw[free], 0), np.median(W[free], 0)
        keep = free & ~trans
        f_raw = np.linalg.norm((W_raw - base_raw)[keep][:, :3], axis=1)
        f = np.linalg.norm((W - base)[keep][:, :3], axis=1)
        fits[source] = dict(params, threshold_dps=THRESHOLD_DPS, deadband_deg=DEADBAND_DEG, direction_source=source,
                            force_raw_n=stats(f_raw), force_comp_n=stats(f),
                            transition_fraction=float(trans[free].mean()), gravity_removed=gravity)
        print(f'  方向来源 = {source}:')
        print('    h (N·m)       ', np.round(params['direction_nm'], 3))
        print('    v (N·m/(°/s)) ', np.round(params['viscous_nm_per_dps'], 3))
        print(f'    TCP 假力（空载、去掉启停时刻 {fits[source]["transition_fraction"]:.0%}）: '
              f'补偿前 {fmt(fits[source]["force_raw_n"])}  ->  补偿后 {fmt(fits[source]["force_comp_n"])} N')
        # cross-validation: fit on T1, test elsewhere in free space
        test = free & ~t1 & ~trans
        if t1.any() and test.sum() > 200:
            p1 = fit_friction(s, data['qd'], data['tau'], t1 & free)
            W1 = wrench_tcp(data, data['tau'] - friction_torque(p1, s, data['qd']))
            f1 = np.linalg.norm((W1 - np.median(W1[test], 0))[test][:, :3], axis=1)
            f0 = np.linalg.norm((W_raw - np.median(W_raw[test], 0))[test][:, :3], axis=1)
            fits[source]['cross_validation'] = dict(raw=stats(f0), comp=stats(f1))
            print(f'    交叉验证（T1 上拟合，用在 T2/T3 上）: {fmt(stats(f0))} -> {fmt(stats(f1))} N')
    out['friction'] = fits
    return fits


def section_t1(data, events, fit, out):
    s = position_direction_series(data['q'], DEADBAND_DEG)
    h = np.array(fit['direction_nm'])
    mean = lambda e: (data['ext'][window(data, e)].mean(0), data['q'][window(data, e)].mean(0),
                      s[window(data, e)][0], wrench_tcp(data, data['ext'])[window(data, e)].mean(0))
    rows = []
    print('\n== T1 同一位置、来的方向相反（只差摩擦） vs 同一方向、位置不同（只差姿态）')
    for axis in ('x', 'y', 'z', 'rx', 'ry', 'rz'):
        ev = {e['label']: e for e in holds(events, 'T1', axis=axis)}
        if not {'origin_from_plus', 'origin_from_minus'} <= ev.keys():
            continue
        a, b = mean(ev['origin_from_plus']), mean(ev['origin_from_minus'])
        d_ext, d_q, d_s = a[0] - b[0], np.abs(a[1] - b[1]).max(), a[2] - b[2]
        predicted = h * d_s
        row = dict(axis=axis, same_pose_q_diff_deg=float(d_q), ext_diff_nm=d_ext.tolist(), direction_diff=d_s.tolist(),
                   predicted_nm=predicted.tolist(), unexplained_nm=(d_ext - predicted).tolist(),
                   force_diff_n=float(np.linalg.norm(a[3][:3] - b[3][:3])))
        if 'plus' in ev:
            c = mean(ev['plus'])    # reached moving +, like origin_from_minus: same last direction, other pose
            row['same_direction_other_pose_force_diff_n'] = float(np.linalg.norm(c[3][:3] - b[3][:3]))
            row['same_direction_other_pose_direction_diff'] = (c[2] - b[2]).tolist()
        rows.append(row)
        print(f'  [{axis}] 两次回到原点的关节差 {d_q:.3f}°；|ΔF| {row["force_diff_n"]:.2f} N'
              + (f'；同方向不同位置 |ΔF| {row["same_direction_other_pose_force_diff_n"]:.2f} N'
                 if 'same_direction_other_pose_force_diff_n' in row else ''))
        print('      实测 Δτ  ', np.round(d_ext, 2))
        print('      摩擦预测 ', np.round(predicted, 2), '  未解释', np.round(d_ext - predicted, 2))
    if rows:
        un = np.abs(np.array([r['unexplained_nm'] for r in rows]))
        meas = np.abs(np.array([r['ext_diff_nm'] for r in rows]))
        print(f'  汇总：方向相反时 |Δτ| 平均 {meas.mean():.3f} N·m，摩擦模型解释后剩 {un.mean():.3f} N·m')
    out['T1'] = rows


def section_t2(data, events, fit, out):
    ev = [e for e in events if e.get('test') == 'T2' and 'start_ns' in e]
    if not ev:
        return
    s = position_direction_series(data['q'], DEADBAND_DEG)
    moving = np.abs(data['qd']).max(1) > THRESHOLD_DPS
    trans = transition_mask(data['t'], s, moving)
    W = wrench_tcp(data, data['tau'] - friction_torque(fit, s, data['qd']))
    rows = []
    print('\n== T2 启停尖峰与速度（摩擦补偿后，相对该段中位数）')
    for e in ev:
        m = window(data, e)
        F = np.linalg.norm((W[m] - np.median(W[m], 0))[:, :3], axis=1)
        row = dict(label=e['label'], max_qd=float(np.abs(data['qd'][m]).max()),
                   in_transition=stats(F[trans[m]]), steady=stats(F[~trans[m]]))
        rows.append(row)
        print(f"  {e['label']:10s} 最大关节速度 {row['max_qd']:4.1f}°/s  启停时刻 {fmt(row['in_transition'])}  |  "
              f"其余 {fmt(row['steady'])} N")
    out['T2'] = rows


def section_t3(data, events, arm, out):
    poses, rows = [], []
    for k in sorted({e['pose'] for e in holds(events, 'T3')}):
        ev = {e['label']: e for e in holds(events, 'T3', pose=k)}
        if not {'side_a', 'side_b'} <= ev.keys():
            continue
        a, b = (window(data, ev[x]) for x in ('side_a', 'side_b'))
        dq = float(np.abs(data['q'][a].mean(0) - data['q'][b].mean(0)).max())
        poses.append(dict(q_deg=((data['q'][a].mean(0) + data['q'][b].mean(0)) / 2).tolist(),
                          ext_torque=((data['ext'][a].mean(0) + data['ext'][b].mean(0)) / 2).tolist()))
        rows.append(dict(pose=k, side_q_diff_deg=dq,
                         half_diff_nm=((data['ext'][a].mean(0) - data['ext'][b].mean(0)) / 2).tolist()))
    print('\n== T3 大角度静态姿态（两侧平均，摩擦抵消）')
    if len(poses) < 3:
        print('  姿态不足 3 个，跳过')
        return None
    fit = fit_payload(poses, arm)
    out['T3'] = dict(poses=rows, payload_fit=fit)
    for r in rows:
        print(f"  姿态 {r['pose'] + 1}: 两侧关节差 {r['side_q_diff_deg']:.2f}°  半差(摩擦) {np.round(r['half_diff_nm'], 2)}")
    print(f"  重力残差：|G| = {np.linalg.norm(fit['G_base_n']):.2f} N（相当于 {fit['mass_residual_kg']:.3f} kg）  "
          f"质心(TCP) {np.round(np.array(fit['com_tcp_m']) * 1000, 1)} mm")
    print(f"  拟合残差 {fit['rms_after_nm']:.3f} N·m（只拟合关节零偏时 {fit['rms_offsets_only_nm']:.3f}）  "
          f"重力方向覆盖 {fit['gravity_direction_span_deg']:.0f}°")
    if np.linalg.norm(fit['com_tcp_m']) > .15:
        print('  注意：质心离 TCP 超过 15 cm，不像真实的夹爪；重力和别的误差可能没分开，后面不扣重力')
        return None
    return fit


def section_t4(data, events, contact, arm, out):
    ev = [e for e in events if e.get('test') == 'T4' and e.get('kind') == 'hold']
    if not ev:
        return
    T_E_A = contact['T_E_A']
    W = wrench_tcp(data, data['ext'])
    rows = []
    print('\n== T4 已知重物挂在 A 点：ΔF 应等于 m·g（竖直向下），A 点力矩应接近 0')
    for k in sorted({e['pose'] for e in ev}):
        seq = [e for e in ev if e['pose'] == k]
        for i, e in enumerate(seq):
            if e['label'] != 'loaded':
                continue
            around = [x for x in (seq[i - 1] if i else None, seq[i + 1] if i + 1 < len(seq) else None)
                      if x is not None and x['label'] == 'unloaded']
            if not around:
                continue
            m = window(data, e)
            idx = np.flatnonzero(m)
            T_B_E = data['T'][data['nearest'][idx[len(idx) // 2]]]
            base = np.mean([W[window(data, x)].mean(0) for x in around], 0)
            dW = W[m].mean(0) - base
            dA = tcp_base_wrench_to_a(dW, T_B_E, T_E_A)
            expected = e['mass_g'] / 1000 * GRAVITY
            unloaded_shift = (float(np.linalg.norm(W[window(data, around[0])].mean(0)[:3] -
                                                   W[window(data, around[-1])].mean(0)[:3])) if len(around) == 2 else None)
            rows.append(dict(pose=k, mass_g=e['mass_g'], expected_n=expected, measured_n=float(np.linalg.norm(dW[:3])),
                             direction_base=(dW[:3] / np.linalg.norm(dW[:3])).tolist(),
                             torque_at_a_nm=float(np.linalg.norm(dA[3:])),
                             unloaded_before_after_shift_n=unloaded_shift))
            r = rows[-1]
            print(f"  姿态 {k + 1}, {r['mass_g']:.0f} g: 期望 {expected:.2f} N, 测得 {r['measured_n']:.2f} N "
                  f"(比值 {r['measured_n'] / expected:.2f}); A 点力矩 {r['torque_at_a_nm']:.3f} N·m; "
                  f"BASE 方向 {np.round(r['direction_base'], 2)}"
                  + (f"; 挂前/挂后空载差 {unloaded_shift:.2f} N" if unloaded_shift is not None else ''))
    if len(rows) > 1:
        d = np.array([r['direction_base'] for r in rows])
        spread = np.degrees(np.arccos(np.clip(d @ d.T, -1, 1))).max()
        print(f'  各次重物方向之间最大夹角 {spread:.1f}°（都应是竖直向下，理想为 0）')
        out['T4_direction_spread_deg'] = float(spread)
    g = out.get('T3', {}).get('payload_fit', {}).get('G_base_n')
    if rows and g is not None and np.linalg.norm(g) > .5:
        mean_dir = np.mean([r['direction_base'] for r in rows], 0)
        ang = np.degrees(np.arccos(abs(np.dot(mean_dir / np.linalg.norm(mean_dir), np.array(g) / np.linalg.norm(g)))))
        print(f'  和 T3 拟合出的重力方向夹角 {ang:.1f}°（不分正负号）')
    out['T4'] = rows


def section_insertion(data, events, contact, friction_doc, directory, want_plot):
    trials = sorted({e['trial'] for e in events if e.get('test') == 'INS' and 'start_ns' in e})
    if not trials:
        return None
    if friction_doc is None:
        print('\n== INS 真实插入：需要 --friction（另一次记录拟合的摩擦参数），跳过')
        return None
    comp = FrictionCompensator(friction_doc)
    tau_f, trusted = np.zeros_like(data['ext']), np.ones(len(data['t']), bool)
    for i in range(len(data['t'])):                     # streaming, in arrival order, as live
        f, state = comp.step(data['q'][i], data['qd'][i], int(data['ns'][i]), data['ref'][i])
        tau_f[i], trusted[i] = f, not state['untrusted_reasons']
    T_E_A = contact['T_E_A']
    to_a = lambda W: np.array([tcp_base_wrench_to_a(w, data['T'][data['nearest'][i]], T_E_A) for i, w in enumerate(W)])
    A_raw, A_comp = to_a(wrench_tcp(data, data['ext'])), to_a(wrench_tcp(data, data['ext'] - tau_f))
    print('\n== INS 真实插入（A 点力，以每次的 pre 空中段清零；摩擦参数来自 ' + str(friction_doc.get('fitted_on')) + '）')
    print('   post = 拔出后回到空中，理想为 0；inserted = 插入后静止；insert = 插入过程峰值；z = A 点 z 轴（插入方向）分量')
    rows, figs = [], []
    for k in trials:
        ev = {e['label']: e for e in events if e.get('test') == 'INS' and e.get('trial') == k and 'start_ns' in e}
        if 'pre' not in ev:
            continue
        row = dict(trial=k)
        for name, A in (('raw', A_raw), ('comp', A_comp)):
            zero = A[window(data, ev['pre'])].mean(0)
            r = {}
            for label in ('inserted', 'post'):
                if label in ev:
                    v = A[window(data, ev[label])].mean(0) - zero
                    r[label] = dict(F=float(np.linalg.norm(v[:3])), Fz=float(v[2]), T=float(np.linalg.norm(v[3:])))
            if 'insert' in ev:
                m = window(data, ev['insert'])
                F = np.linalg.norm(A[m][:, :3] - zero[:3], axis=1)
                r['insert_peak_F'] = float(F.max())
                r['insert_trusted_fraction'] = float(trusted[m].mean())
            row[name] = r
        rows.append(row)
        fmt_r = lambda r, key: (f"{r[key]['F']:5.2f} N (z {r[key]['Fz']:+5.2f})" if key in r else '   n/a')
        print(f"  第 {k + 1} 次  post: 原始 {fmt_r(row['raw'], 'post')} -> 补偿 {fmt_r(row['comp'], 'post')}"
              f"  |  inserted: 原始 {fmt_r(row['raw'], 'inserted')} -> 补偿 {fmt_r(row['comp'], 'inserted')}"
              + (f"  |  insert 峰值 {row['comp']['insert_peak_F']:.1f} N，可信帧 {row['comp']['insert_trusted_fraction']:.0%}"
                 if 'insert_peak_F' in row['comp'] else ''))
    post = [(r['raw']['post']['F'], r['comp']['post']['F']) for r in rows if 'post' in r['raw']]
    if post:
        raw, cmp_ = np.array(post).T
        print(f'  汇总：拔出回到空中后的残留力  原始 平均 {raw.mean():.2f} 最大 {raw.max():.2f} N  ->  '
              f'补偿 平均 {cmp_.mean():.2f} 最大 {cmp_.max():.2f} N')
    if want_plot:
        plot_insertion(data, events, trials, A_raw, A_comp, trusted, directory)
    return rows


def plot_insertion(data, events, trials, A_raw, A_comp, trusted, directory):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(len(trials), 1, figsize=(15, 3.2 * len(trials)), squeeze=False)
    colors = dict(pre='grey', insert='orange', inserted='red', extract='orange', post='grey')
    for ax, k in zip(axes[:, 0], trials):
        ev = [e for e in events if e.get('test') == 'INS' and e.get('trial') == k and 'start_ns' in e]
        a, b = min(e['start_ns'] for e in ev) - 2e9, max(e['end_ns'] for e in ev) + 1e9
        m = (data['ns'] >= a) & (data['ns'] <= b)
        pre = [e for e in ev if e['label'] == 'pre']
        zero_c = A_comp[window(data, pre[0])].mean(0) if pre else 0
        zero_r = A_raw[window(data, pre[0])].mean(0) if pre else 0
        t = data['t'][m]
        ax.plot(t, (A_comp[m] - zero_c)[:, :3], lw=.9)
        ax.plot(t, np.linalg.norm((A_raw[m] - zero_r)[:, :3], axis=1), 'k:', lw=.8)
        ax.plot(t[~trusted[m]], np.zeros((~trusted[m]).sum()), 'k|', ms=4)
        for e in ev:
            ax.axvspan((e['start_ns'] - data['ns'][0]) / 1e9, (e['end_ns'] - data['ns'][0]) / 1e9,
                       color=colors.get(e['label'], 'g'), alpha=.12)
        ax.set_ylabel(f'trial {k + 1}  N at A'); ax.grid(alpha=.3)
    axes[0, 0].legend(['Fx_A comp', 'Fy_A comp', 'Fz_A comp', '|F| raw'], loc='upper left', ncol=4)
    plt.tight_layout()
    path = Path(directory) / 'insertion.png'
    plt.savefig(path, dpi=60)
    print('  图:', path)


def plot(data, events, fit, directory):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('\n(没有 matplotlib，跳过画图)')
        return
    s = position_direction_series(data['q'], DEADBAND_DEG)
    W0 = wrench_tcp(data, data['ext'])
    W1 = wrench_tcp(data, data['tau'] - friction_torque(fit, s, data['qd']))
    fig, ax = plt.subplots(4, 1, figsize=(16, 11), sharex=True)
    ax[0].plot(data['t'], W0[:, :3] - np.median(W0, 0)[:3]); ax[0].set_ylabel('F raw N')
    ax[1].plot(data['t'], W1[:, :3] - np.median(W1, 0)[:3]); ax[1].set_ylabel('F comp N')
    ax[2].plot(data['t'], data['ext']); ax[2].set_ylabel('ext torque Nm')
    ax[3].plot(data['t'], np.abs(data['qd']).max(1), 'k', lw=.6); ax[3].set_ylabel('max |qd|')
    colors = dict(T0='grey', T1='y', T2='c', T3='m', T4='r')
    for e in events:
        if 'start_ns' in e:
            a, b = ((e['start_ns'] - data['ns'][0]) / 1e9, (e['end_ns'] - data['ns'][0]) / 1e9)
            for x in ax:
                x.axvspan(a, b, color=colors.get(e.get('test'), 'g'), alpha=.15)
    for x in ax:
        x.grid(alpha=.3)
    ax[0].legend(['Fx', 'Fy', 'Fz'], loc='upper left')
    plt.tight_layout()
    path = Path(directory) / 'analysis.png'
    plt.savefig(path, dpi=60)
    print('\n图:', path)


# ---------------------------------------------------------------- commands
def cmd_analyse(args):
    data, events = load(args.directory)
    if args.contact_frame is None:      # the grasp measured for this recording, else the assumed A
        own = Path(args.directory) / 'contact_frame.json'
        args.contact_frame = str(own if own.exists() else DEFAULT_CONTACT)
    print('A 点 (T_E_A):', args.contact_frame)
    contact = load_contact_frame(args.contact_frame)
    if not np.allclose(contact['tcp']['tool_xyzabc'], data['tool_xyzabc'], atol=1e-6):
        raise SystemExit(f"contact frame TCP {contact['tcp']['tool_xyzabc']} != recording TCP {data['tool_xyzabc']}")
    arm = CorrectedArm('left', data['tool_xyzabc'])
    print(f"{len(data['t'])} 帧, {data['t'][-1]:.0f} 秒, {len(events)} 个标记; TCP {data['tool_xyzabc']}; "
          f"控制器 tool_dyna {data['controller_tool_dyna']}")
    skipped = [f"{e.get('test')}:{e.get('label')}" for e in events if e.get('kind') == 'skipped']
    if skipped:
        print('跳过的步骤:', ', '.join(skipped))
    events = exclusion(data, events, args.exclude)
    warn_large_torque(data, events)
    print('正在计算雅可比……', flush=True)
    kinematics(data, arm)
    out = dict(schema=FRICTION_SCHEMA, directory=str(Path(args.directory).resolve()), tool_xyzabc=data['tool_xyzabc'],
               controller_tool_dyna=data['controller_tool_dyna'], contact_frame=str(args.contact_frame))
    section_t0(data, events, out)
    payload = section_t3(data, events, arm, out)
    if payload is not None:
        remove_gravity(data, payload)
    fits = section_fit(data, events, out)
    fit = fits['position']
    section_t1(data, events, fit, out)
    section_t2(data, events, fit, out)
    section_t4(data, events, contact, arm, out)
    friction_doc = json.loads(Path(args.friction).read_text()) if args.friction else None
    out['INS'] = section_insertion(data, events, contact, friction_doc, args.directory, args.plot)
    if any(e.get('test') == 'T1' for e in events):
        doc = friction_document(fits['position'], 'left', str(Path(args.directory).resolve()))
        (Path(args.directory) / 'joint_friction.json').write_text(json.dumps(doc, indent=1))
        print('\n摩擦参数写入', Path(args.directory) / 'joint_friction.json')
    if args.plot:
        plot(data, events, fit, args.directory)
    path = Path(args.directory) / 'analysis.json'
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print('\n结果写入', path)


def cmd_compare(args):
    """Repeatability: B's free-space fake force with A's parameters vs with its own."""
    a, b = (json.loads((Path(d) / 'analysis.json').read_text()) for d in (args.a, args.b))
    pa, pb = a['friction']['position'], b['friction']['position']
    print('两次记录的摩擦参数（方向来源 = 位置死区）')
    for key, label in (('direction_nm', 'h N·m'), ('viscous_nm_per_dps', 'v N·m/(°/s)')):
        x, y = np.array(pa[key]), np.array(pb[key])
        print(f'  {label:12s} A {np.round(x, 3)}\n  {"":12s} B {np.round(y, 3)}\n  {"":12s} 差 {np.round(y - x, 3)}')
    data, events = load(args.b)
    kinematics(data, CorrectedArm('left', data['tool_xyzabc']))
    free = free_space_mask(data, events)
    s = position_direction_series(data['q'], DEADBAND_DEG)
    keep = free & ~transition_mask(data['t'], s, np.abs(data['qd']).max(1) > THRESHOLD_DPS)
    for label, params in (('不补偿', None), ('用 A 的参数', pa), ('用 B 自己的参数', pb)):
        tau = data['ext'] if params is None else data['ext'] - friction_torque(params, s, data['qd'])
        W = wrench_tcp(data, tau)
        print(f'  B 的空载假力，{label:8s}: {fmt(stats(np.linalg.norm((W - np.median(W[free], 0))[keep][:, :3], axis=1)))} N')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'compare':
        p = argparse.ArgumentParser(description='compare friction parameters of two recordings')
        p.add_argument('cmd'); p.add_argument('a'); p.add_argument('b')
        return cmd_compare(p.parse_args(argv))
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('directory')
    p.add_argument('--contact-frame', help='default: DIR/contact_frame.json if recorded, else the assumed A')
    p.add_argument('--plot', action='store_true')
    p.add_argument('--friction', help='joint_friction.json from another recording, used for INS trials')
    p.add_argument('--exclude', nargs='*', default=[], type=lambda x: tuple(map(float, x.split('-'))),
                   help='time spans to drop, seconds from start, e.g. 920-970')
    cmd_analyse(p.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
