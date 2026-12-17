"""Move one arm to a joint target in position mode at low speed (controller-planned).

THIS MOVES THE ROBOT. Only for SMALL moves near a known-safe pose. 2026-11-04 incident: a large
mirror move (J3 147 deg, J5 100 deg, J1 79 deg) grazed the robot torso: the clearance check models
only the two arms (not the torso, table, fixtures), and the controller does NOT move joints
synchronously (fast joints arrive first), so the real path differs from the straight joint path
checked here. For large repositioning use teleop under direct observation.

Needs the controller link (stop the receiver first). Shows start, target
and per-joint change, waits for Enter, then switches the arm to position mode with the given
velocity/acceleration ratio and sends the single joint target; the controller plans a smooth
joint-space move. Ctrl+C re-targets the current position (stops). Optionally refuses targets
whose straight joint path comes closer than --min-clearance to the other arm (arm centre lines,
left gripper modelled to --left-tool m beyond the flange).

  python -m attention_insertion.tools.joint_move --arm right --target -86.7 -96.3 68.1 -79.5 -5.9 -7.3 -19.8
  python -m attention_insertion.tools.joint_move --arm right --mirror-left        # mirror of the left arm now
"""
import argparse
import sys
import time

import numpy as np

MIRROR = np.array([-1, 1, -1, 1, -1, 1, -1])      # left <-> right mirror (fitted, 2026-11-04)
INDEX = dict(left=0, right=1)


def _segment(a, alpha, d, theta):
    al, th = np.radians(alpha), np.radians(theta)
    Rx = np.array([[1, 0, 0, 0], [0, np.cos(al), -np.sin(al), 0], [0, np.sin(al), np.cos(al), 0], [0, 0, 0, 1]])
    Rz = np.array([[np.cos(th), -np.sin(th), 0, 0], [np.sin(th), np.cos(th), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    Tx, Tz = np.eye(4), np.eye(4)
    Tx[0, 3], Tz[2, 3] = a / 1000, d / 1000
    return Rx @ Tx @ Rz @ Tz


def arm_points(model, q, arm, tool_m=0.):
    """Joint origins (+ tool tip) in the LEFT MDH frame, metres."""
    rows = np.array(model.fk_correction[arm]['corrected_mdh_mm_deg'], float)
    T, pts = np.eye(4), [np.zeros(3)]
    for i in range(7):
        T = T @ _segment(*rows[i, :3], rows[i, 3] + q[i])
        pts.append(T[:3, 3].copy())
    T = T @ _segment(*rows[7])
    pts.append(T[:3, 3].copy())
    if tool_m:
        pts.append((T @ np.r_[0, 0, tool_m, 1])[:3])
    P = np.array(pts)
    if arm == 'right':
        Ainv = np.linalg.inv(np.array(model.alignment['right_mdh_from_left_mdh_T'], float))
        P = (Ainv[:3, :3] @ P.T).T + Ainv[:3, 3]
    return P


def _seg_dist(p1, p2, q1, q2, n=21):
    d, best = q2 - q1, np.inf
    for s in np.linspace(0, 1, n):
        a = p1 + s * (p2 - p1)
        t = np.clip(np.dot(a - q1, d) / max(np.dot(d, d), 1e-12), 0, 1)
        best = min(best, np.linalg.norm(a - (q1 + t * d)))
    return best


def clearance(PL, PR):
    """Min distance between the two arms' centre lines from the elbow outward (shoulders are fixed)."""
    return min(_seg_dist(PL[i], PL[i + 1], PR[k], PR[k + 1])
               for i in range(2, len(PL) - 1) for k in range(2, len(PR) - 1))


def path_clearance(model, arm, q_start, q_target, q_other, left_tool, steps=41):
    other = 'left' if arm == 'right' else 'right'
    P_other = arm_points(model, q_other, other, left_tool if other == 'left' else 0.)
    out = []
    for a in np.linspace(0, 1, steps):
        P = arm_points(model, q_start + a * (q_target - q_start), arm, left_tool if arm == 'left' else 0.)
        out.append(clearance(P_other, P) if arm == 'right' else clearance(P, P_other))
    return np.array(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--arm', required=True, choices=('left', 'right'))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--target', type=float, nargs=7, help='joint target, degrees')
    g.add_argument('--mirror-left', action='store_true', help='right arm: mirror of the left arm current joints')
    p.add_argument('--speed-pct', type=float, default=10., help='controller velocity/acceleration ratio (1-30 %%)')
    p.add_argument('--min-clearance', type=float, default=.15, help='m between arm centre lines; 0 disables the check')
    p.add_argument('--left-tool', type=float, default=.25, help='m of gripper + module beyond the left flange')
    p.add_argument('--tolerance', type=float, default=.3, help='deg: target reached when every joint is within this')
    p.add_argument('--timeout', type=float, default=90.)
    p.add_argument('--max-change', type=float, default=15., help='deg: refuse targets moving any joint more than this')
    p.add_argument('--robot-ip', default='192.168.14.190')
    p.add_argument('--dry-run', action='store_true', help='read joints and check clearance only (read-only link)')
    args = p.parse_args(argv)
    if not 1. <= args.speed_pct <= 30.:
        p.error('--speed-pct must be within 1-30')
    if args.max_change <= 0:
        p.error('--max-change must be positive')
    if args.mirror_left and args.arm != 'right':
        p.error('--mirror-left moves the right arm')
    import marvin_stereo
    from ..interfaces.sdk_readonly import ReadonlyLink
    model = marvin_stereo.StereoRobot()
    link = ReadonlyLink(args.arm, args.robot_ip)
    try:
        n, obj = link.native, INDEX[args.arm]
        rt = n.get_rt_dict()
        for i in (0, 1):
            if rt['arms'][i]['state']['err']:
                raise SystemExit(f'arm {i} has controller error {rt["arms"][i]["state"]["err"]}')
        q_left = np.array(rt['arms'][0]['fb']['fb_pos'], float)
        q_right = np.array(rt['arms'][1]['fb']['fb_pos'], float)
        q_now = q_left if args.arm == 'left' else q_right
        q_other = q_right if args.arm == 'left' else q_left
        target = MIRROR * q_left if args.mirror_left else np.array(args.target, float)
        print(f'{args.arm} now   ', np.round(q_now, 2))
        print(f'{args.arm} target', np.round(target, 2))
        print('change (deg)  ', np.round(target - q_now, 1), f'  largest {np.abs(target - q_now).max():.1f}')
        if np.abs(target - q_now).max() > args.max_change:
            raise SystemExit(f'refused: a joint would move {np.abs(target - q_now).max():.1f} deg (> --max-change '
                             f'{args.max_change:g}); large moves are done by teleop under observation')
        if args.min_clearance > 0:
            c = path_clearance(model, args.arm, q_now, target, q_other, args.left_tool)
            print(f'clearance to the other arm: at target {c[-1] * 1000:.0f} mm, along the straight joint path min '
                  f'{c.min() * 1000:.0f} mm (centre lines; arms are ~100 mm thick)')
            if c.min() < args.min_clearance:
                raise SystemExit(f'refused: clearance below {args.min_clearance * 1000:.0f} mm; move the other arm away first')
        if args.dry_run:
            return
        input(f'{args.arm} 臂将以 {args.speed_pct:g}% 速度在位置模式下移动到目标。确认路径安全、手在急停旁，按回车开始（Ctrl+C 取消）：')
        ret = n.switch_to_position_mode(obj, 2000, args.speed_pct, args.speed_pct)
        if ret != 0 or n.current_state(obj) != 1:
            raise SystemExit(f'switch to position mode failed: {ret}, state {n.current_state(obj)}')
        n.runtime_set_joint_pos_cmd(obj, [float(v) for v in q_now])          # hold first, then target
        time.sleep(.2)
        ret = n.runtime_set_joint_pos_cmd(obj, [float(v) for v in target])
        if ret != 0:
            raise SystemExit(f'target refused: {ret}')
        start = time.monotonic()
        try:
            while time.monotonic() - start < args.timeout:
                rt = n.get_rt_dict()
                arm = rt['arms'][obj]
                if arm['state']['err']:
                    raise SystemExit(f'controller error {arm["state"]["err"]} during the move')
                q = np.array(arm['fb']['fb_pos'], float)
                left = np.abs(target - q).max()
                print(f'\r  remaining max {left:6.2f} deg', end='', flush=True)
                if left < args.tolerance:
                    print('\n到位。')
                    return
                time.sleep(.1)
            print('\n超时，停在当前位置。')
            n.runtime_set_joint_pos_cmd(obj, [float(v) for v in n.get_rt_dict()['arms'][obj]['fb']['fb_pos']])
        except KeyboardInterrupt:
            n.runtime_set_joint_pos_cmd(obj, [float(v) for v in n.get_rt_dict()['arms'][obj]['fb']['fb_pos']])
            print('\n已中断，停在当前位置。')
    finally:
        link.close()


if __name__ == '__main__':
    sys.exit(main())
