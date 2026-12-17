"""How jerky is teleop motion? Compare receiver settings on recorded /tj/info/sdk_feedback.

Record each setting with the receiver started accordingly, moving the 3D mouse steadily
(a few back-and-forth strokes along one axis, then one rotation axis):

  python -m attention_insertion.data.record_sdk_feedback --output local/smooth/<name> --duration 40 --note '<setting>'
  python -m attention_insertion.tools.smoothness local/smooth/A local/smooth/B ...

For every steady stroke (receiver command moving for >= 1 s; 0.3 s trimmed at both ends) and
every joint moving > 0.3 deg/s on average, it reports the 2-10 Hz velocity ripple divided by
the mean speed, for the receiver command and for the measured joint, and how often the
measured speed of the fastest joint drops below 30 % of its mean ("near stops" per second).
Ripple in the command comes from the input side (3D mouse steps); extra ripple in the
measured motion comes from the controller / joint (impedance, friction).

The TCP columns are what the eye judges: TCP speed (corrected FK of the measured joints)
2-10 Hz ripple / mean speed, and TCP stalls per second (TCP speed below 30 % of the commanded
TCP speed). With the same scripted input (tools.scripted_motion) on 2026-11-04 they separated
the visibly jerky left arm (46-54 %, 0.9-1.9 stalls/s) from the right arm (8-19 %, 0) and
position mode (3 %); joint ripple alone (both arms ~22 %) did not.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..data.sdk_feedback_log import read_log

MOVING_DPS, MIN_STROKE_S, TRIM_S = .5, 1., .3


def frame_time(records):
    """Seconds from the controller's 1 kHz rt_frame counter (unwrapped). Receive times bunch up when
    queued messages arrive together (e.g. right after subscribing), which fakes huge velocities."""
    if all(r['msg'].get('rt_frame') is not None for r in records):
        from .friction_analysis import unwrap_frames
        frames = unwrap_frames([r['msg']['rt_frame'] for r in records])
        return (frames - frames[0]) / 1000.
    return (np.array([r['receive_ns'] for r in records]) - records[0]['receive_ns']) / 1e9


def load(directory):
    records = sorted(read_log(directory), key=lambda r: r['receive_ns'])
    records = [r for r in records if r['msg'].get('q_deg') is not None and r['msg'].get('reference_joint_deg') is not None]
    t = frame_time(records)
    get = lambda k: np.array([r['msg'][k] for r in records], float)
    meta_path = Path(directory) / 'sdk_feedback_meta.json'
    note = json.loads(meta_path.read_text()).get('note', '') if meta_path.exists() else ''
    mid = records[len(records) // 2]['msg']
    return dict(t=t, q=get('q_deg'), qd=get('qd'), ref=get('reference_joint_deg'), note=note,
                arm='right' if mid.get('arm') == 'B' else 'left', tool=mid.get('tool_xyzabc'))


def tcp_metrics(d, runs, every=2):
    """(TCP speed ripple, stalls per second) over the strokes; None without the corrected FK package."""
    try:
        from ..geometry.corrected_fk import CorrectedArm
        arm = CorrectedArm(d['arm'], d['tool'] or [0.] * 6)
    except Exception:
        return None, None
    ripples, stalls, seconds = [], 0, 0.
    for idx in runs:
        idx = idx[::every]
        if len(idx) < 40:
            continue
        t = d['t'][idx]
        dt = float(np.median(np.diff(t)))
        P = np.array([arm.tcp(x)[:3, 3] for x in d['q'][idx]])
        R = np.array([arm.tcp(x)[:3, 3] for x in d['ref'][idx]])
        v = np.linalg.norm(np.gradient(P, t, axis=0), axis=1)
        v_cmd = np.linalg.norm(np.gradient(R, t, axis=0), axis=1)
        ripples.append(band_std(v, dt) / max(v.mean(), 1e-9))
        slow = v < .3 * np.median(v_cmd)
        stalls += int(np.count_nonzero(np.diff(slow.astype(int)) == 1))
        seconds += t[-1] - t[0]
    if not ripples:
        return None, None
    return float(np.median(ripples)), stalls / max(seconds, 1e-9)


def band_std(x, dt, lo=2., hi=10.):
    x = np.asarray(x, float) - np.mean(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), dt)
    X[(f < lo) | (f > hi)] = 0
    return float(np.fft.irfft(X, len(x)).std())


def strokes(t, v_ref):
    """Index ranges where the command moves steadily."""
    moving = np.abs(v_ref).max(1) > MOVING_DPS
    out, start = [], None
    for i, m in enumerate(np.r_[moving, False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            a, b = start, i
            start = None
            if t[b - 1] - t[a] >= MIN_STROKE_S + 2 * TRIM_S:
                keep = (t >= t[a] + TRIM_S) & (t <= t[b - 1] - TRIM_S)
                out.append(np.flatnonzero(keep))
    return out


def analyse(directory):
    d = load(directory)
    t, dt = d['t'], np.median(np.diff(d['t']))
    v_ref = np.gradient(d['ref'], t, axis=0)
    rows = []
    for idx in strokes(t, v_ref):
        for j in range(7):
            speed = np.abs(d['qd'][idx, j]).mean()
            if speed < .3:
                continue
            rows.append(dict(joint=j + 1, speed=float(speed),
                             command=band_std(v_ref[idx, j], dt) / max(np.abs(v_ref[idx, j]).mean(), 1e-6),
                             measured=band_std(d['qd'][idx, j], dt) / speed))
        main = int(np.argmax(np.abs(d['qd'][idx]).mean(0)))
        v = np.abs(d['qd'][idx, main])
        low = v < .3 * v.mean()
        d.setdefault('stops', []).append(np.count_nonzero(np.diff(low.astype(int)) == 1) / (t[idx[-1]] - t[idx[0]]))
    if not rows:
        return dict(directory=str(directory), note=d['note'], strokes=0)
    tcp_ripple, tcp_stalls = tcp_metrics(d, strokes(t, v_ref))
    r = lambda key: float(np.median([x[key] for x in rows]))
    return dict(directory=str(directory), note=d['note'], strokes=len(d.get('stops', [])), joint_samples=len(rows),
                command_ripple=r('command'), measured_ripple=r('measured'),
                near_stops_per_s=float(np.mean(d['stops'])), mean_speed_dps=r('speed'),
                tcp_ripple=tcp_ripple, tcp_stalls_per_s=tcp_stalls)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('directories', nargs='+')
    args = p.parse_args(argv)
    print(f"{'recording':28s} {'strokes':>7s} {'cmd ripple':>10s} {'joint ripple':>12s} {'TCP ripple':>10s} {'TCP stalls/s':>12s}  note")
    for directory in args.directories:
        r = analyse(directory)
        if not r['strokes']:
            print(f"{Path(directory).name:28s} {'0':>7s}  (no steady stroke found)  {r['note']}")
            continue
        tcp = (f"{r['tcp_ripple']:10.0%} {r['tcp_stalls_per_s']:12.2f}" if r['tcp_ripple'] is not None else f"{'-':>10s} {'-':>12s}")
        print(f"{Path(directory).name:28s} {r['strokes']:7d} {r['command_ripple']:10.0%} {r['measured_ripple']:12.0%} {tcp}  {r['note']}")
    print('ripple = 2-10 Hz fluctuation / mean speed (median over strokes); joint: moving joints; TCP: end-effector '
          'speed from the corrected FK (what the eye sees). TCP stalls: TCP speed < 30 % of the commanded TCP speed.')


if __name__ == '__main__':
    sys.exit(main())
