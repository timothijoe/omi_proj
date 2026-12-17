"""Hand-guide one arm in the controller's joint drag mode, then hold it where it was left.

The controller compensates gravity in drag mode; you push the arm by hand. With --mirror-left
the screen shows, live, how far each joint is from the mirror of the left arm's current pose.
Enter (or Ctrl+C) switches the arm to position mode holding the pose it is in. Needs the
controller link (stop the receiver first).

  python -m attention_insertion.tools.hand_guide --arm right --mirror-left [--reset-error]
"""
import argparse
import select
import sys
import time

import numpy as np

from .joint_move import INDEX, MIRROR

# The README example K [3,3,3,2,1,1,1] held the arm at its start pose on this controller
# (2026-11-04: could not be moved by hand), so K is a pull-back stiffness: default 0.
DRAG_D = [.2] * 7
STATE_DRAG_JOINT = 5


def hold_here(n, obj, timeout=20.):
    """Leave drag mode into position mode holding the current pose.

    The controller refuses the switch while the arm moves ("not allowed ... it is moving"), and a
    single attempt once left the arm in drag mode drifting upward (2026-11-04), so retry until
    accepted while the operator steadies the arm."""
    print('\n正在切回位置模式：请扶稳手臂让它停住……', flush=True)
    end, ret = time.monotonic() + timeout, None
    while time.monotonic() < end:
        ret = n.switch_to_position_mode(obj, 500, 10., 10.)
        if ret == 0 and n.current_state(obj) == 1:
            q = [float(v) for v in n.get_rt_dict()['arms'][obj]['fb']['fb_pos']]
            n.runtime_set_joint_pos_cmd(obj, q)
            return ret, q, 1
        time.sleep(.05)
    q = [float(v) for v in n.get_rt_dict()['arms'][obj]['fb']['fb_pos']]
    return ret, q, n.current_state(obj)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--arm', required=True, choices=('left', 'right'))
    p.add_argument('--mirror-left', action='store_true', help='show the distance to the mirror of the left arm')
    p.add_argument('--reset-error', action='store_true', help='clear a controller error on this arm first (arm does not move)')
    p.add_argument('--drag-k', type=float, default=.3,
                   help='N·m/deg pull-back stiffness in drag mode; 0 lets the right arm drift upward (gravity over-compensated)')
    p.add_argument('--robot-ip', default='192.168.14.190')
    args = p.parse_args(argv)
    if not 0. <= args.drag_k <= 3.:
        p.error('--drag-k must be within 0-3')
    from ..interfaces.sdk_readonly import ReadonlyLink
    link = ReadonlyLink(args.arm, args.robot_ip)
    n, obj = link.native, INDEX[args.arm]
    try:
        rt = n.get_rt_dict()
        state = rt['arms'][obj]['state']
        if state['err']:
            if not args.reset_error:
                raise SystemExit(f'{args.arm} arm has controller error {state["err"]}; check the arm, then rerun with --reset-error')
            print('reset_error ->', n.reset_error(obj, 5000))
            time.sleep(1.)
            state = n.get_rt_dict()['arms'][obj]['state']
            if state['err']:
                raise SystemExit(f'error still present: {state}')
        target = MIRROR * np.array(rt['arms'][0]['fb']['fb_pos'], float) if args.mirror_left else None
        if target is not None:
            print('mirror target', np.round(target, 1))
        input(f'{args.arm} 臂将切到关节拖动模式（控制器补偿重力，可以用手推动）。扶住手臂，按回车开始：')
        ret = n.switch_to_drag_joint(obj, 2000, [args.drag_k] * 7, DRAG_D)
        if ret != 0 or n.current_state(obj) != STATE_DRAG_JOINT:
            raise SystemExit(f'switch to joint drag failed: {ret}, state {n.current_state(obj)}')
        print('拖动模式中。用手把手臂移到想要的位置；完成后按回车，手臂会停在当前位置。')
        try:
            while True:
                arm = n.get_rt_dict()['arms'][obj]
                if arm['state']['err']:
                    print(f'\ncontroller error {arm["state"]["err"]}')
                    break
                q = np.array(arm['fb']['fb_pos'], float)
                if target is not None:
                    line = '离镜像目标还差 ' + ' '.join(f'J{j + 1}{d:+6.1f}' for j, d in enumerate(target - q))
                else:
                    line = 'q ' + ' '.join(f'{v:6.1f}' for v in q)
                print('\r' + line, end='', flush=True)
                if select.select([sys.stdin], [], [], .2)[0]:
                    sys.stdin.readline()
                    break
        except KeyboardInterrupt:
            pass
        ret, q, st = hold_here(n, obj)
        if st == 1:
            print(f'已切回位置模式并保持在 {np.round(q, 2).tolist()}')
        else:
            print(f'!!! 未能切回位置模式（返回 {ret}，状态 {st}），手臂仍在拖动模式，可能继续漂移：请扶住手臂或按急停，'
                  f'然后重新运行本程序结束拖动。')
    finally:
        link.close()


if __name__ == '__main__':
    sys.exit(main())
