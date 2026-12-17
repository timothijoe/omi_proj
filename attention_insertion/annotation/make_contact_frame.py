"""Create or inspect a T_E_A contact-frame file. Offline only; no ROS, no robot.

  # A measured in the TCP frame, z along TCP x (example only; check the real axis)
  python3 -m attention_insertion.annotation.make_contact_frame manual \
      --position-mm 15 0 0 --z-axis 1 0 0 --output local/attention/contact/grasp01.json --grasp-id grasp01

  # z from a recorded push (TCP displacement between two receive times of an sdk_feedback log)
  python3 -m attention_insertion.annotation.make_contact_frame axis-from-log \
      --log local/attention/ep01 --start-ns T0 --end-ns T1 [--position-mm 0 0 15 --output FILE]

  python3 -m attention_insertion.annotation.make_contact_frame show FILE
"""
import argparse
import json
import sys

import numpy as np

from ..data.sdk_feedback_log import read_log
from ..interfaces.sdk_feedback import load_contact_frame
from .contact_frame import (DEFAULT_TOOL_XYZABC, contact_document, contact_transform, describe,
                            insertion_axis_in_tcp, write_document)


def add_common(p, require_position):
    p.add_argument('--position-mm', nargs=3, type=float, required=require_position, metavar=('X', 'Y', 'Z'),
                   help='A origin in the --measured-in frame, millimetres')
    p.add_argument('--measured-in', choices=('tcp', 'flange'), default='tcp')
    p.add_argument('--x-hint', nargs=3, type=float, metavar=('X', 'Y', 'Z'),
                   help='axis projected to define A x (default TCP x)')
    p.add_argument('--calib-mode', choices=('measure', 'identity'), default='measure')
    p.add_argument('--tool-xyzabc', nargs=6, type=float, default=DEFAULT_TOOL_XYZABC,
                   help='receiver tool_xyzabc this file belongs to (mm, deg)')
    p.add_argument('--grasp-id')
    p.add_argument('--note', default='')
    p.add_argument('--output')
    p.add_argument('--overwrite', action='store_true')


def nearest(records, ns):
    i = int(np.argmin([abs(r['receive_ns'] - ns) for r in records]))
    record = records[i]
    if not record['msg'].get('tcp_pose'):
        raise ValueError(f'log record near {ns} has no tcp_pose')
    return record


def finish(args, z_axis, source, inputs):
    if args.calib_mode == 'identity' and any(args.tool_xyzabc):
        raise SystemExit('calib_mode identity means TCP = flange; use --tool-xyzabc 0 0 0 0 0 0')
    T = contact_transform(args.position_mm, z_axis, measured_in=args.measured_in,
                          tool_xyzabc=args.tool_xyzabc, x_hint=args.x_hint)
    doc = contact_document(T, tool_xyzabc=args.tool_xyzabc, calib_mode=args.calib_mode,
                           source=source, inputs=inputs, grasp_id=args.grasp_id, note=args.note)
    print(json.dumps(doc['summary'], ensure_ascii=False, indent=1))
    if args.output:
        print('WROTE', write_document(args.output, doc, overwrite=args.overwrite))
    else:
        print('(preview only; pass --output to write)')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    manual = sub.add_parser('manual', help='A from measured position and axis')
    add_common(manual, True)
    # No default: with tool_xyzabc [5,0,200,-180,-90,0], TCP z is flange x while
    # the 200 mm offset runs along flange z (= TCP x). Choose the axis explicitly.
    manual.add_argument('--z-axis', nargs=3, type=float, required=True, metavar=('X', 'Y', 'Z'),
                        help='A z in the --measured-in frame; no default, check the TCP axes first')
    from_log = sub.add_parser('axis-from-log', help='A z from TCP motion in an sdk_feedback log')
    add_common(from_log, False)
    from_log.add_argument('--log', required=True)
    from_log.add_argument('--start-ns', type=int, required=True)
    from_log.add_argument('--end-ns', type=int, required=True)
    show = sub.add_parser('show', help='validate and summarise a contact-frame file')
    show.add_argument('file')
    args = parser.parse_args(argv)

    if args.command == 'show':
        contact = load_contact_frame(args.file)
        print(json.dumps(dict(tcp=contact['tcp'], source=contact.get('source'),
                              grasp_id=contact.get('grasp_id'), created=contact.get('created'),
                              **describe(contact['T_E_A'], contact['tcp']['tool_xyzabc'])),
                         ensure_ascii=False, indent=1))
        return
    if args.command == 'manual':
        finish(args, args.z_axis, 'manual_measurement',
               dict(position_mm=args.position_mm, z_axis=args.z_axis, x_hint=args.x_hint,
                    measured_in=args.measured_in))
        return
    records = read_log(args.log)
    start, end = nearest(records, args.start_ns), nearest(records, args.end_ns)
    axis, travel = insertion_axis_in_tcp(start['msg']['tcp_pose'], end['msg']['tcp_pose'])
    print(f'TCP travel {travel:.2f} mm; axis in TCP frame {np.round(axis, 4).tolist()}; '
          f'angle to TCP z {np.degrees(np.arccos(np.clip(axis[2], -1, 1))):.1f} deg')
    if args.position_mm is None:
        return
    if args.measured_in != 'tcp':
        sys.exit('axis-from-log gives z in the TCP frame; give --position-mm in tcp as well')
    finish(args, axis, 'manual_position_axis_from_log',
           dict(position_mm=args.position_mm, log=args.log, start_receive_ns=start['receive_ns'],
                end_receive_ns=end['receive_ns'], travel_mm=travel, x_hint=args.x_hint, measured_in='tcp'))


if __name__ == '__main__':
    main()
