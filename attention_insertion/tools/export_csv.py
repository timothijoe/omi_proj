"""Export a recorded /tj/info/sdk_feedback log (100 Hz) to CSV for analysis in any tool.

  python -m attention_insertion.tools.export_csv local/smooth/C0 [--output C0.csv]

Columns: controller frame time (s, 1 kHz counter), receive time, then per joint the receiver
command, the controller-received command (if recorded), measured position, velocity,
external torque, controller feed-forward torque (if recorded). Degrees, deg/s, N·m.
"""
import argparse
import csv
import sys
from pathlib import Path

from ..data.sdk_feedback_log import read_log
from .smoothness import frame_time

FIELDS = [('reference_joint_deg', 'cmd_sent_deg'), ('controller_cmd_deg', 'cmd_received_deg'), ('q_deg', 'q_deg'),
          ('qd', 'qd_dps'), ('ext_torque', 'ext_torque_nm'), ('ffd_torque_nm', 'ffd_torque_nm')]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('directory')
    p.add_argument('--output', help='default: DIR/trajectory.csv')
    args = p.parse_args(argv)
    records = sorted(read_log(args.directory), key=lambda r: r['receive_ns'])
    records = [r for r in records if r['msg'].get('q_deg') is not None]
    t = frame_time(records)
    present = [(key, name) for key, name in FIELDS if all(r['msg'].get(key) is not None for r in records)]
    out = Path(args.output or Path(args.directory) / 'trajectory.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'rt_frame', 'receive_ns'] + [f'{name}_{j + 1}' for _, name in present for j in range(7)])
        for ti, r in zip(t, records):
            m = r['msg']
            w.writerow([f'{ti:.3f}', m.get('rt_frame'), r['receive_ns']] + [v for key, _ in present for v in m[key][:7]])
    print(f'wrote {out}: {len(records)} rows, columns {[name for _, name in present]}')


if __name__ == '__main__':
    sys.exit(main())
