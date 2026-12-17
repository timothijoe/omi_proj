"""Lock one arm in position mode at its current pose (e.g. before taking the gripper off).

In impedance the controller compensates the configured tool; removing the tool then pushes the
arm upward. Position mode holds the pose stiffly. Stop the receiver first (single link). The
next receiver start switches the arm back to its own mode at the pose it finds.

  python -m attention_insertion.tools.hold_position --arm left
"""
import argparse
import sys

import numpy as np

from .hand_guide import hold_here
from .joint_move import INDEX


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--arm', required=True, choices=('left', 'right'))
    p.add_argument('--robot-ip', default='192.168.14.190')
    args = p.parse_args(argv)
    from ..interfaces.sdk_readonly import ReadonlyLink
    link = ReadonlyLink(args.arm, args.robot_ip)
    n, obj = link.native, INDEX[args.arm]
    try:
        state = n.get_rt_dict()['arms'][obj]['state']
        if state['err']:
            raise SystemExit(f'{args.arm} arm has controller error {state["err"]}; not touching it')
        ret, q, st = hold_here(n, obj)
        if st != 1:
            raise SystemExit(f'!!! could not enter position mode (return {ret}, state {st}); hold the arm / use the e-stop')
        print(f'{args.arm} arm locked in position mode at {np.round(q, 2).tolist()}')
    finally:
        link.close()


if __name__ == '__main__':
    sys.exit(main())
