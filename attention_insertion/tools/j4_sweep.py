"""Sweep left-arm J4 alone and log it, to find out where the J4 torque ripple comes from.

Moves only J4 (first toward negative, then back to the start), with the receiver's tool settings,
in joint impedance or position mode. The log has the sdk_feedback.jsonl layout (at the command rate).
The ripple is locked to the J4 angle (docs/design/sdk-48-upgrade-20261106.md); a sweep over at least
2 motor revolutions (3.6 deg each) at two speeds, in both modes, resolves its orders and shows whether
the impedance torque loop is what turns it into motion.

THIS MOVES THE ROBOT, and swinging J4 also swings the TCP (about 10 mm per degree). The receiver must be
off (the controller accepts one link). The TCP travel is printed and confirmed before any motion.
On abort or Ctrl+C the stream stops and the controller holds the last target; the arm stays in that mode.

  python -m attention_insertion.tools.j4_sweep local/smooth/E1_imp_4 --mode impedance --speed 4
  python -m attention_insertion.tools.j4_sweep local/smooth/E1_imp_4 --mode impedance --speed 4 --dry-run
"""
import argparse
import configparser
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import j4_ilc
from .scripted_motion import velocity_profile
from ..interfaces.sdk_readonly import ROBOT_IP, SDK_DIR

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ros2/arm_delta_cmd'))

ROBOT_INI = ROOT / 'local/controller_backup/20261109_161916/files/robot.ini'
JOINT = 3                                                   # J4
ARM, ARM_INDEX = 'A', 0
RATE = 200.
MODES = dict(impedance=3, position=1)                       # receiver start_mode numbers
TOOL_KINE = [5., 0., 200., -180., -90., 0.]
TOOL_DYNA = [1.3, 0., 0., 70., 0., 0., 0., 0., 0., 0.]
IMP_K = [6., 6., 6., 5., 3., 3., 2.]
IMP_D = [.3] * 7
IMP_VEL_ACC_PCT = (10., 10.)
MAX_AMPLITUDE, MAX_SPEED = 15., 8.                          # deg, deg/s
LIMIT_MARGIN = 5.                                           # deg kept from the controller joint limit
MAX_J4_ERROR, MAX_OTHER_DRIFT = 3., 1.5                     # deg; stop if exceeded
MAX_LATE_S = .1
MAX_CORRECTION, MAX_CORRECTION_STEP = .1, .01               # deg, deg per command (j4_ilc table)
HOLD_S = 1.                                                 # logged standing still before and after


class Abort(RuntimeError):
    pass


def offsets(amplitude, speed, ramp, pause, cycles, rate=RATE):
    """J4 offset (deg) at each command: hold, -amplitude and back `cycles` times, hold."""
    position, out = 0., [0.] * int(HOLD_S * rate)
    for v in velocity_profile(amplitude, speed, ramp, pause, cycles, rate):
        position -= v / rate
        out.append(position)
    return out + [out[-1]] * int(HOLD_S * rate)


def joint_limits(path=ROBOT_INI, joint=JOINT):
    ini = configparser.ConfigParser(strict=False)
    ini.optionxform = str
    ini.read(path)
    basic = ini[f'R.A0.L{joint}.BASIC']
    return float(basic['LimitNeg']), float(basic['LimitPos'])


def check_range(q0, amplitude, limits):
    """Refuse a sweep that would come within LIMIT_MARGIN of the joint limit."""
    low, high = limits
    if q0[JOINT] - amplitude < low + LIMIT_MARGIN or q0[JOINT] > high - LIMIT_MARGIN:
        raise Abort(f'J4 {q0[JOINT]:.1f} - {amplitude:g} deg is too close to the limits [{low:g}, {high:g}]')


def tcp_travel_mm(kine, q0, amplitude):
    """Straight-line TCP displacement between the start and the far end of the sweep."""
    tool = kine.xyzabc_to_mat4x4(TOOL_KINE)
    far = list(q0)
    far[JOINT] -= amplitude
    points = []
    for q in (q0, far):
        flange = kine.fk(q)
        if not flange or not tool:
            raise Abort('FK failed; cannot show the TCP travel')
        points.append([sum(flange[r][k] * tool[k][3] for k in range(4)) for r in range(3)])
    return [b - a for a, b in zip(*points)]


def check_feedback(status, q, q0, target):
    if status['err_code']:
        raise Abort(f'controller error {status["err_code"]}')
    error = abs(q[JOINT] - target[JOINT])
    if error > MAX_J4_ERROR:
        raise Abort(f'J4 tracking error {error:.2f} deg')
    drift = max(abs(a - b) for k, (a, b) in enumerate(zip(q, q0)) if k != JOINT)
    if drift > MAX_OTHER_DRIFT:
        raise Abort(f'another joint drifted {drift:.2f} deg')


def table_corrections(table, q0_joint, path, speed, rate=RATE):
    """Correction for each command of the path; refused if the table asks for too much."""
    corrected = j4_ilc.corrections(table, q0_joint + np.array(path), np.gradient(path) * rate, speed)
    if np.abs(corrected).max() > MAX_CORRECTION:
        raise Abort(f'table correction {np.abs(corrected).max():.3f} deg exceeds {MAX_CORRECTION} deg')
    if np.abs(np.diff(corrected)).max() > MAX_CORRECTION_STEP:
        raise Abort(f'table correction changes {np.abs(np.diff(corrected)).max():.4f} deg in one command')
    return corrected


def stream(robot, q0, path, log, rate=RATE, clock=time.perf_counter, sleep=time.sleep, correction=None):
    """Send the J4 offsets on an absolute schedule; every tick logs the feedback and checks it.

    `correction` (deg per command) is added to what is sent; the log keeps the ideal target in target_deg.
    """
    start = clock()
    target = list(q0)
    for i, offset in enumerate(path):
        target[JOINT] = q0[JOINT] + offset
        sent = list(target)
        if correction is not None:
            sent[JOINT] += float(correction[i])
        if not robot.set_joint_cmd_pose(arm=ARM, joints=sent):
            raise Abort(f'command rejected: {robot.last_return}')
        status = robot.subscribe()['states'][ARM_INDEX]
        sample = robot.load_feedback(ARM_INDEX)
        log(dict(sample, target_deg=list(target), sent_deg=sent, valid=True, reason='ok'))
        check_feedback(status, sample['q_deg'], q0, target)
        due = start + (i + 1) / rate
        if clock() - due > MAX_LATE_S:
            raise Abort(f'command loop {clock() - due:.3f} s late')
        while clock() < due:
            sleep(min(due - clock(), .001))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('output', help='new directory')
    p.add_argument('--mode', required=True, choices=sorted(MODES))
    p.add_argument('--amplitude', type=float, default=10., help='deg per stroke')
    p.add_argument('--speed', type=float, default=4., help='deg/s at constant speed')
    p.add_argument('--ramp', type=float, default=.6, help='s of smooth acceleration / deceleration')
    p.add_argument('--pause', type=float, default=1., help='s standing still between strokes')
    p.add_argument('--cycles', type=int, default=3)
    p.add_argument('--note', default='')
    p.add_argument('--table', help='j4_ilc correction table added to the sent target (impedance mode only)')
    p.add_argument('--dry-run', action='store_true', help='print the profile only; does not connect')
    args = p.parse_args(argv)
    if not (0 < args.amplitude <= MAX_AMPLITUDE and 0 < args.speed <= MAX_SPEED):
        p.error(f'keep amplitude within (0, {MAX_AMPLITUDE:g}] and speed within (0, {MAX_SPEED:g}]')
    if args.table and args.mode != 'impedance':
        p.error('--table only applies in impedance mode')
    table = json.loads(Path(args.table).read_text()) if args.table else None
    output = Path(args.output)
    if output.exists():
        p.error(f'{output} already exists')
    path = offsets(args.amplitude, args.speed, args.ramp, args.pause, args.cycles)
    steady = args.amplitude - args.speed * args.ramp
    print(f'J4 {args.mode}: {args.cycles} x (-{args.amplitude:g} deg and back) at {args.speed:g} deg/s, '
          f'{len(path) / RATE:.1f} s; constant speed over {steady:.1f} deg = {steady / 3.6:.1f} motor rev; '
          f'lowest offset {min(path):.3f}, final {path[-1]:+.3f} deg')
    if args.dry_run:
        return 0

    from arm_delta_cmd.sdk04 import Kinematics04, Robot04, load_sdk
    robot = Robot04(load_sdk(SDK_DIR))
    robot.connect(ROBOT_IP)
    samples = []
    try:
        print(f'SDK / 控制器版本：{robot.sdk_version} / {robot.controller_version}')
        status = robot.subscribe()
        if status['states'][ARM_INDEX]['err_code']:
            raise Abort(f'controller error {status["states"][ARM_INDEX]["err_code"]}; clear it first')
        q0 = list(status['outputs'][ARM_INDEX]['fb_joint_pos'])
        print('当前左臂关节角：', [round(v, 2) for v in q0])
        check_range(q0, args.amplitude, joint_limits())
        if table:
            planned = table_corrections(table, q0[JOINT], path, args.speed)
            print(f'修正表 {args.table}：rms {planned.std() * 1000:.1f} mdeg，'
                  f'峰值 {np.abs(planned).max() * 1000:.1f} mdeg，生效 {np.count_nonzero(planned)} / {len(path)} 个指令')
        travel = tcp_travel_mm(Kinematics04(robot, ARM_INDEX), q0, args.amplitude)
        print(f'J4 将从 {q0[JOINT]:.2f} 转到 {q0[JOINT] - args.amplitude:.2f} deg 再回来；'
              f'TCP 位移（基座系）{[round(v, 1) for v in travel]} mm，'
              f'共 {math.sqrt(sum(v * v for v in travel)):.1f} mm。')
        input('机器人将按上面的轨迹运动。确认这段路径是空的、手在急停旁，按回车开始（Ctrl+C 取消）：')
        if not robot.set_tool(arm=ARM, kineParams=TOOL_KINE, dynamicParams=TOOL_DYNA):
            raise Abort(f'set_tool failed: {robot.last_return}')
        if not robot.switch_mode(ARM, MODES[args.mode], IMP_K, IMP_D, IMP_VEL_ACC_PCT):
            raise Abort(f'mode switch failed: {robot.last_return}')
        q1 = list(robot.subscribe()['outputs'][ARM_INDEX]['fb_joint_pos'])
        if max(abs(a - b) for a, b in zip(q0, q1)) > .5:
            raise Abort('the arm moved during the mode switch')
        output.mkdir(parents=True)
        finished = False
        try:
            correction = table_corrections(table, q1[JOINT], path, args.speed) if table else None
            stream(robot, q1, path, lambda s: samples.append(dict(host_ns=time.time_ns(), **s)), correction=correction)
            finished = True
            print('完成。')
        except KeyboardInterrupt:
            print('已中断：停止下发，控制器保持最后的目标。')
        except Abort as error:
            print('中止：', error)
        with open(output / 'sdk_feedback.jsonl', 'w') as f:
            for s in samples:
                f.write(json.dumps(dict(receive_ns=s['host_ns'], msg=s)) + '\n')
        (output / 'sdk_feedback_meta.json').write_text(json.dumps(dict(
            schema='attention-j4-sweep-v1', note=args.note, mode=args.mode, finished=finished,
            amplitude_deg=args.amplitude, speed_deg_s=args.speed, ramp_s=args.ramp, pause_s=args.pause,
            cycles=args.cycles, rate_hz=RATE, q0_deg=q1, table=args.table, imp_k=IMP_K, imp_d=IMP_D, tool_kine=TOOL_KINE,
            tool_dyna=TOOL_DYNA, versions=[robot.sdk_version, robot.controller_version],
            samples=len(samples)), ensure_ascii=False, indent=1))
        print(f'记录 {len(samples)} 帧 -> {output}')
        return 0 if finished else 1
    except KeyboardInterrupt:
        print('已取消。')
        return 1
    except Abort as error:
        print('中止：', error)
        return 1
    finally:
        robot.release_robot()


if __name__ == '__main__':
    sys.exit(main())
