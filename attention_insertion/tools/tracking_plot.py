"""Command vs feedback tracking plots, one column per recording (e.g. impedance / position / PD).

  python -m attention_insertion.tools.tracking_plot local/smooth/C0 local/smooth/C4 local/smooth/C8_pd \\
      --output local/smooth/tracking.png [--joint 5] [--window 4]
  python -m attention_insertion.tools.tracking_plot local/smooth/C14_scripted_y --positions --markers \\
      --output local/smooth/positions_C14.svg          # vector: .svg or .pdf

Per recording it takes the longest steady stroke (receiver command moving), the joint that
moves most in it (or --joint), and plots: positions (receiver command, controller-received
command when recorded, measured), velocities, and tracking error command - measured.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from ..data.sdk_feedback_log import read_log
from .smoothness import band_std, frame_time, strokes


def load(directory):
    records = sorted(read_log(directory), key=lambda r: r['receive_ns'])
    for r in records:                                          # j4_sweep logs name the command target_deg
        if 'target_deg' in r['msg']:
            r['msg'].setdefault('reference_joint_deg', r['msg']['target_deg'])
    records = [r for r in records if r['msg'].get('q_deg') is not None and r['msg'].get('reference_joint_deg') is not None]
    t = frame_time(records)
    get = lambda k: np.array([r['msg'][k] for r in records], float)
    received = [r['msg'].get('controller_cmd_deg') for r in records]
    return dict(t=t, q=get('q_deg'), qd=get('qd'), ref=get('reference_joint_deg'),
                received=np.array(received, float) if all(v is not None for v in received) else None)


def pick(d, joint=None, window=None):
    v_ref = np.gradient(d['ref'], d['t'], axis=0)
    runs = strokes(d['t'], v_ref)
    if not runs:
        raise SystemExit('no steady stroke found')
    run = max(runs, key=len)
    j = joint - 1 if joint else int(np.argmax(np.abs(d['qd'][run]).mean(0)))
    a, b = d['t'][run[0]] - .8, d['t'][run[-1]] + .8          # include start and stop
    if window:
        b = min(b, a + window)
    return j, (d['t'] >= a) & (d['t'] <= b)


def plot_positions(args, plt):
    fig, axes = plt.subplots(7, len(args.directories), figsize=(7 * len(args.directories), 15), squeeze=False, sharex='col')
    for col, directory in enumerate(args.directories):
        d = load(directory)
        for j in range(7):
            ax = axes[j, col]
            marker = dict(marker='.', ms=2.5) if args.markers else {}
            ax.plot(d['t'], d['ref'][:, j], 'r', lw=1, label='position command', **marker)
            if d['received'] is not None:
                ax.plot(d['t'], d['received'][:, j], 'm--', lw=.8, label='controller received')
            ax.plot(d['t'], d['q'][:, j], 'k', lw=.8, label='measured position', **marker)
            ax.set_ylabel(f'J{j + 1} deg')
            ax.grid(alpha=.3)
        axes[0, col].set_title(Path(directory).name)
        axes[0, col].legend(fontsize=7, loc='best')
        axes[-1, col].set_xlabel('s')
    plt.tight_layout()
    plt.savefig(args.output, dpi=60)
    print('wrote', args.output)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('directories', nargs='+')
    p.add_argument('--output', required=True)
    p.add_argument('--joint', type=int, help='1-7; default: the joint moving most in each stroke')
    p.add_argument('--window', type=float, help='seconds to show (default: whole stroke)')
    p.add_argument('--markers', action='store_true', help='mark every sample (zoom into an .svg/.pdf to see steps)')
    p.add_argument('--positions', action='store_true',
                   help='plain view: every joint, position command vs measured over the whole recording')
    args = p.parse_args(argv)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if args.positions:
        return plot_positions(args, plt)
    fig, axes = plt.subplots(3, len(args.directories), figsize=(6 * len(args.directories), 9), squeeze=False)
    for col, directory in enumerate(args.directories):
        d = load(directory)
        j, m = pick(d, args.joint, args.window)
        t = d['t'][m] - d['t'][m][0]
        ref, q = d['ref'][m, j], d['q'][m, j]
        # differentiate the whole recording, then cut: no edge artefacts at the window start
        v_ref = np.convolve(np.gradient(d['ref'][:, j], d['t']), np.ones(5) / 5, 'same')[m]
        v_q = d['qd'][m, j]
        ax = axes[:, col]
        ax[0].plot(t, ref, 'r', lw=1.2, label='receiver command')
        if d['received'] is not None:
            ax[0].plot(t, d['received'][m, j], 'm--', lw=1, label='controller received')
        ax[0].plot(t, q, 'k', lw=1, label='measured')
        ax[1].plot(t, v_ref, 'r', lw=1, label='command')
        ax[1].plot(t, v_q, 'k', lw=.8, label='measured')
        ax[2].plot(t, ref - q, 'b', lw=1, label='command - measured')
        if d['received'] is not None:
            ax[2].plot(t, d['received'][m, j] - q, 'm--', lw=.8, label='received - measured')
        steady = np.abs(v_ref) > .5 * np.percentile(np.abs(v_ref), 95)
        ripple = band_std(v_q[steady], np.median(np.diff(t))) / max(np.abs(v_q[steady]).mean(), 1e-6) if steady.sum() > 50 else np.nan
        ax[0].set_title(f'{Path(directory).name}  J{j + 1}  (2-10 Hz ripple {ripple:.0%})')
        ax[0].set_ylabel('deg'); ax[1].set_ylabel('deg/s'); ax[2].set_ylabel('tracking error deg'); ax[2].set_xlabel('s')
        for a in ax:
            a.grid(alpha=.3)
            a.legend(fontsize=7, loc='best')
    plt.tight_layout()
    plt.savefig(args.output, dpi=70)
    print('wrote', args.output)


if __name__ == '__main__':
    sys.exit(main())
