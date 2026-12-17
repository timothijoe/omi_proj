"""Iterative learning of a J4 target correction from repeated j4_sweep runs; offline, touches no robot.

The J4 ripple repeats with the joint angle, so the tracking deviation of one run predicts the next.
The table holds, per motion direction, a correction (deg) added to the sent J4 target, indexed by the
target angle at send time. The arm reaches a target about one lag later, so indexing the measured
deviation by the measured angle lines the correction up with no explicit lag.

  python -m attention_insertion.tools.j4_ilc learn local/smooth/E1_imp_4 TABLE.json
  python -m attention_insertion.tools.j4_ilc learn local/smooth/F1 TABLE2.json --previous TABLE.json
  python -m attention_insertion.tools.j4_ilc report local/smooth/E1_imp_4 local/smooth/F1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

JOINT = 3
RATE = 200.
MOTOR_REV_DEG = 3.6                                        # robot.ini Ratio1=100
GRID_STEP = .02                                            # deg
MAX_ORDER = 14.                                            # highest harmonic per motor revolution kept
TAPER_DEG = .4                                             # the correction fades to zero at the table ends
MAX_CORRECTION = .1                                        # deg
TRIM_S = .15
DIRECTIONS = dict(neg=-1, pos=1)


def read_run(directory):
    """J4 ideal target and measured angle at the fixed command rate."""
    target, q = [], []
    with open(Path(directory) / 'sdk_feedback.jsonl') as f:
        for line in f:
            msg = json.loads(line)['msg']
            target.append(msg['target_deg'][JOINT])
            q.append(msg['q_deg'][JOINT])
    return np.array(target), np.array(q)


def segments(target, rate=RATE):
    """(direction name, first, last) of each constant-speed stroke."""
    v = np.gradient(target) * rate
    speed = np.percentile(np.abs(v), 95)
    out, trim = [], int(TRIM_S * rate)
    for name, sign in DIRECTIONS.items():
        on, i = np.abs(v - sign * speed) < .03 * speed, 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                if j - i > 2 * trim + .5 * rate:
                    out.append((name, i + trim, j - trim))
                i = j + 1
            else:
                i += 1
    return sorted(out, key=lambda s: s[1])


def deviation(target, q, first, last):
    """Measured minus ideal over one stroke; the cubic removes the constant lag and slow load changes."""
    u = np.linspace(-1., 1., last - first)
    e = q[first:last] - target[first:last]
    return e - np.polyval(np.polyfit(u, e, 3), u)


def stroke_profiles(target, q, grid, name, rate=RATE):
    profiles = []
    for direction, first, last in segments(target, rate):
        if direction == name:
            e, angle = deviation(target, q, first, last), q[first:last]
            order = np.argsort(angle)
            profiles.append(np.interp(grid, angle[order], e[order], left=0., right=0.))
    return np.array(profiles)


def lowpass(values):
    """Keep harmonics up to MAX_ORDER per motor revolution."""
    frequency = np.fft.rfftfreq(len(values), GRID_STEP) * MOTOR_REV_DEG
    spectrum = np.fft.rfft(values)
    spectrum[frequency > MAX_ORDER] = 0.
    return np.fft.irfft(spectrum, len(values))


def taper(n):
    edge = min(int(TAPER_DEG / GRID_STEP), n // 2)
    window = np.ones(n)
    ramp = .5 - .5 * np.cos(np.pi * np.arange(edge) / max(edge, 1))
    window[:edge], window[n - edge:] = ramp, ramp[::-1]
    return window


def new_grid(target, q, name, rate=RATE):
    spans = [(q[first:last].min(), q[first:last].max())
             for direction, first, last in segments(target, rate) if direction == name]
    if not spans:
        raise ValueError(f'no constant-speed {name} stroke in the run')
    low, high = max(s[0] for s in spans), min(s[1] for s in spans)
    return np.arange(low, high, GRID_STEP)


def learn(target, q, previous=None, gain=.6, rate=RATE):
    """One learning step: previous correction minus gain times the run's mean deviation."""
    table = dict(schema='attention-j4-ilc-table-v1', joint=JOINT, gain=gain, max_order=MAX_ORDER, directions={})
    for name in DIRECTIONS:
        if previous:
            grid = np.array(previous['directions'][name]['angle_deg'])
            old = np.array(previous['directions'][name]['correction_deg'])
        else:
            grid = new_grid(target, q, name, rate)
            old = np.zeros(len(grid))
        update = lowpass(stroke_profiles(target, q, grid, name, rate).mean(0)) * taper(len(grid))
        table['directions'][name] = dict(angle_deg=grid.tolist(),
                                         correction_deg=np.clip(old - gain * update, -MAX_CORRECTION, MAX_CORRECTION).tolist())
    return table


def corrections(table, targets, velocities, speed):
    """Correction to add to each sent target; follows the speed through the ramps, zero when standing."""
    out = np.zeros(len(targets))
    weight = np.clip(np.abs(velocities) / speed, 0., 1.)
    for name, sign in DIRECTIONS.items():
        entry = table['directions'][name]
        mask = np.sign(velocities) == sign
        out[mask] = (weight * np.interp(targets, entry['angle_deg'], entry['correction_deg'], left=0., right=0.))[mask]
    return out


def report_run(directory):
    target, q = read_run(directory)
    line = []
    for name in DIRECTIONS:
        grid = new_grid(target, q, name)
        profiles = stroke_profiles(target, q, grid, name)
        line.append(f'{name}: {profiles.std() * 1000:5.1f} mdeg ({len(profiles)} strokes)')
    return f'{Path(directory).name:22s} ' + ' | '.join(line)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('learn')
    s.add_argument('run')
    s.add_argument('output')
    s.add_argument('--previous')
    s.add_argument('--gain', type=float, default=.6)
    s = sub.add_parser('report')
    s.add_argument('runs', nargs='+')
    args = p.parse_args(argv)
    if args.cmd == 'report':
        for run in args.runs:
            print(report_run(run))
        return 0
    output = Path(args.output)
    if output.exists():
        p.error(f'{output} already exists')
    previous = json.loads(Path(args.previous).read_text()) if args.previous else None
    table = learn(*read_run(args.run), previous=previous, gain=args.gain)
    table['source'] = dict(run=args.run, previous=args.previous)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(table))
    for name, entry in table['directions'].items():
        values = np.array(entry['correction_deg'])
        print(f'{name}: {len(values)} points, J4 {entry["angle_deg"][0]:.2f} .. {entry["angle_deg"][-1]:.2f} deg, '
              f'correction rms {values.std() * 1000:.1f}, peak {np.abs(values).max() * 1000:.1f} mdeg')
    print('写入', output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
