"""Guided recording for the joint-friction / payload / known-force tests (T0-T4).

The robot is moved only by you, with the usual SpacePilot teleop; this tool
only subscribes to /tj/info/sdk_feedback, records every message and writes a
label for each step. Hold windows start when you press Enter and are checked
for stillness.

  source scripts/env_ros.sh
  python -m attention_insertion.tools.friction_protocol run local/friction/20261104_a
  python -m attention_insertion.tools.friction_protocol run local/friction/20261105_repeat --tests T0 T1
  python -m attention_insertion.tools.friction_analysis local/friction/20261104_a
  python -m attention_insertion.tools.friction_protocol run local/friction/20261104_ins --tests INS --hold 3
  python -m attention_insertion.tools.friction_analysis local/friction/20261104_ins \
      --friction local/friction/20261104_a/joint_friction.json

At every prompt: Enter = go, s = skip this step, q = stop and save.
"""
import argparse
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..data.sdk_feedback_log import FeedbackLogWriter
from ..interfaces.feedback_joints import DOMAIN_ID, TOPIC

PROTOCOL_SCHEMA = 'attention-friction-protocol-v1'
EVENTS_NAME = 'events.jsonl'
STILL_SPREAD_DEG = .02
STILL_QD = .3
AXES = [('x', 'mm', 10), ('y', 'mm', 10), ('z', 'mm', 10), ('rx', 'deg', 5), ('ry', 'deg', 5), ('rz', 'deg', 5)]


def _axis_name(axis):
    return ('绕 ' + axis[1] + ' 轴转') if axis.startswith('r') else ('沿 ' + axis)


def protocol(tests, poses=8, weight_poses=2, trials=5):
    """Ordered steps; each dict has test, kind (timed/hold/free/weight), say, labels."""
    steps = []
    if 'T0' in tests:
        steps.append(dict(test='T0', kind='timed', seconds=60., label='rest',
                          say='T0 静止基线：手臂停住，模块不碰任何东西，人也别碰机器人。按 Enter 开始 60 秒。'))
    if 'T1' in tests:
        for axis, unit, size in AXES:
            name = _axis_name(axis)
            steps += [
                dict(test='T1', kind='hold', axis=axis, label='origin_start',
                     say=f'T1 [{axis}] 停在这个轴的"原点"位置。停稳后按 Enter（记录 5 秒）。'),
                dict(test='T1', kind='hold', axis=axis, label='plus',
                     say=f'T1 [{axis}] {name} 正方向移动约 {size} {unit}，停稳后按 Enter。'),
                dict(test='T1', kind='hold', axis=axis, label='origin_from_plus',
                     say=f'T1 [{axis}] 往负方向回到原点（尽量回到同一位置），停稳后按 Enter。'),
                dict(test='T1', kind='hold', axis=axis, label='minus',
                     say=f'T1 [{axis}] 继续往负方向再移动约 {size} {unit}，停稳后按 Enter。'),
                dict(test='T1', kind='hold', axis=axis, label='origin_from_minus',
                     say=f'T1 [{axis}] 往正方向回到原点，停稳后按 Enter。')]
    if 'T2' in tests:
        for axis in ('x', 'rz'):
            for speed in ('slow', 'medium', 'fast'):
                word = dict(slow='慢', medium='中等', fast='快（在你觉得安全的范围内）')[speed]
                steps.append(dict(test='T2', kind='free', axis=axis, speed=speed, label=f'{axis}_{speed}',
                                  say=f'T2 [{axis}] 按 Enter 开始，以{word}速度{_axis_name(axis)}来回 3 次'
                                      f'（幅度同 T1），每次换向前停 1 秒；做完停稳再按 Enter 结束。'))
    if 'T3' in tests:
        for k in range(poses):
            steps += [
                dict(test='T3', kind='hold', pose=k, label='side_a',
                     say=f'T3 姿态 {k + 1}/{poses}：把夹爪倾斜或翻滚 20-40°（每个姿态和之前的都不同），'
                         f'停稳后按 Enter。'),
                dict(test='T3', kind='hold', pose=k, label='side_b',
                     say=f'T3 姿态 {k + 1}/{poses}：沿刚才的方向再多转约 2°，再转回到同一姿态（从另一侧回来），'
                         f'停稳后按 Enter。')]
    if 'T4' in tests:
        for k in range(weight_poses):
            steps.append(dict(test='T4', kind='weight', pose=k, label='weights',
                              say=f'T4 已知外力 {k + 1}/{weight_poses}：把手臂停在一个插入时常见的姿态'
                                  f'{"（和上一个不同）" if k else ""}，细绳系在模块头部（A 点）。'
                                  f'先不挂重物，停稳后按 Enter。'))
    if 'INS' in tests:
        for k in range(trials):
            n = f'插入 {k + 1}/{trials}'
            steps += [
                dict(test='INS', kind='hold', trial=k, label='pre',
                     say=f'{n}：把模块移到插口前方约 1-2 cm 的空中（不碰任何东西），停稳后按 Enter。这段是本次的零点。'),
                dict(test='INS', kind='free', trial=k, label='insert',
                     say=f'{n}：按 Enter 开始，按平时的方式把模块插进去；插到位、停住后再按 Enter。'),
                dict(test='INS', kind='hold', trial=k, label='inserted',
                     say=f'{n}：保持插入状态、手离开鼠标，按 Enter。'),
                dict(test='INS', kind='free', trial=k, label='extract',
                     say=f'{n}：按 Enter 开始，把模块拔出来，退回插口前方的空中；停住后再按 Enter。'),
                dict(test='INS', kind='hold', trial=k, label='post',
                     say=f'{n}：在空中停稳（不碰任何东西），按 Enter。')]
    return steps


class Recorder:
    """Background subscription: writes every message and keeps recent joints for stillness checks."""

    def __init__(self, directory, meta, domain_id):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        self.rclpy = rclpy
        self.context = rclpy.Context()
        rclpy.init(context=self.context, domain_id=domain_id)
        self.node = rclpy.create_node('attention_friction_protocol', context=self.context)
        self.writer = FeedbackLogWriter(directory, meta)
        self.events = open(Path(directory) / EVENTS_NAME, 'w', encoding='utf-8')
        self.recent = deque(maxlen=3000)
        self.lock = threading.Lock()
        self.first = None
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=200)
        self.node.create_subscription(String, TOPIC, self._on_message, qos)
        self.node.create_timer(1.0, self.writer.flush)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def now(self):
        return self.node.get_clock().now().nanoseconds

    def _on_message(self, msg):
        receive_ns = self.now()
        with self.lock:
            self.writer.write(receive_ns, msg.data)
            data = json.loads(msg.data)
            if self.first is None and data.get('q_deg') is not None:
                self.first = data
            if data.get('q_deg') is not None:
                self.recent.append((receive_ns, data['q_deg'], data.get('qd')))

    def window(self, start_ns, end_ns):
        with self.lock:
            return [r for r in self.recent if start_ns <= r[0] <= end_ns]

    def event(self, record):
        self.events.write(json.dumps(record, ensure_ascii=False) + '\n')
        self.events.flush()

    def close(self):
        self.executor.shutdown()
        self.thread.join(timeout=2)
        with self.lock:
            self.writer.close()
        self.events.close()
        self.node.destroy_node()
        self.rclpy.shutdown(context=self.context)


def stillness(rows):
    if len(rows) < 10:
        return dict(still=False, reason=f'only {len(rows)} feedback messages in the window')
    q = np.array([r[1] for r in rows])
    qd = np.array([r[2] for r in rows if r[2] is not None])
    spread = float(np.ptp(q, axis=0).max())
    qd_max = float(np.abs(qd).max()) if len(qd) else None
    still = spread < STILL_SPREAD_DEG and (qd_max is None or qd_max < STILL_QD)
    return dict(still=still, q_spread_deg=spread, qd_max=qd_max, messages=len(rows),
                reason=None if still else f'arm moved (joint spread {spread:.3f} deg, max |qd| {qd_max})')


def ask(prompt):
    answer = input(prompt + ' > ').strip().lower()
    if answer == 'q':
        raise KeyboardInterrupt
    return answer


def hold(rec, step, seconds, extra=None):
    """Record a still window; offers a redo when it was not still."""
    while True:
        start = rec.now()
        print(f'  记录中 {seconds:.0f} 秒，别动……', flush=True)
        time.sleep(seconds)
        end = rec.now()
        check = stillness(rec.window(start, end))
        record = dict({k: v for k, v in step.items() if k != 'say'}, kind='hold', start_ns=start, end_ns=end,
                      **check, **(extra or {}))
        if check['still']:
            rec.event(record)
            print(f'  好（关节最大变化 {check["q_spread_deg"]:.4f}°）', flush=True)
            return
        print('  ' + check['reason'], flush=True)
        if ask('  Enter = 停稳后重录，k = 仍然保留这段') == 'k':
            rec.event(record)
            return


def run_step(rec, step, hold_s, weight_hold_s):
    print('\n' + step['say'], flush=True)
    if ask('') == 's':
        rec.event(dict({k: v for k, v in step.items() if k != 'say'}, kind='skipped', t_ns=rec.now()))
        return
    if step['kind'] == 'timed':
        hold(rec, step, step['seconds'])
    elif step['kind'] == 'hold':
        hold(rec, step, hold_s)
    elif step['kind'] == 'free':
        start = rec.now()
        print('  记录中……做完停稳后按 Enter', flush=True)
        ask('')
        rec.event(dict({k: v for k, v in step.items() if k != 'say'}, start_ns=start, end_ns=rec.now()))
    elif step['kind'] == 'weight':
        hold(rec, dict(step, label='unloaded'), weight_hold_s)
        while True:
            answer = ask('  挂上一个已知重物，输入它的质量（克，含绳和挂钩），等它不晃了按 Enter；'
                         '直接 Enter = 这个姿态做完')
            if not answer:
                return
            try:
                grams = float(answer)
            except ValueError:
                print('  请输入数字（克）', flush=True)
                continue
            hold(rec, dict(step, label='loaded'), weight_hold_s, dict(mass_g=grams))
            ask('  取下重物，停稳（不要碰到机器人）后按 Enter')
            hold(rec, dict(step, label='unloaded'), weight_hold_s)


def cmd_run(args):
    steps = protocol(args.tests, args.poses, args.weight_poses, args.trials)
    meta = dict(schema='attention-sdk-feedback-log-v1', protocol=PROTOCOL_SCHEMA, tests=args.tests,
                poses=args.poses, weight_poses=args.weight_poses, trials=args.trials, hold_s=args.hold, weight_hold_s=args.weight_hold,
                started_unix=time.time(), ros_domain=args.ros_domain_id, note=args.note, topic=TOPIC,
                receive_clock='node ROS clock (system time); events.jsonl uses the same clock')
    if args.contact_frame:
        from ..interfaces.sdk_feedback import load_contact_frame
        load_contact_frame(args.contact_frame)          # refuse a broken file before recording
        meta['contact_frame'] = str(Path(args.contact_frame).resolve())
    rec = Recorder(args.output, meta, args.ros_domain_id)
    if args.contact_frame:
        (Path(args.output) / 'contact_frame.json').write_bytes(Path(args.contact_frame).read_bytes())
    try:
        deadline = time.monotonic() + 5.
        while rec.first is None and time.monotonic() < deadline:
            time.sleep(.1)
        if rec.first is None:
            raise SystemExit(f'no feedback on {TOPIC} (ROS domain {args.ros_domain_id}); start the receiver first')
        first = rec.first
        if first.get('arm') != 'A':
            raise SystemExit(f'receiver arm is {first.get("arm")}, expected A (left)')
        print(f'收到反馈：TCP {first.get("tool_xyzabc")}，控制器工具 {first.get("controller_tool")}', flush=True)
        print(f'共 {len(steps)} 步。任何提示下：Enter 继续，s 跳过，q 结束并保存。', flush=True)
        for i, step in enumerate(steps):
            print(f'\n[{i + 1}/{len(steps)}]', end='', flush=True)
            run_step(rec, step, args.hold, args.weight_hold)
        print('\n全部完成。', flush=True)
    except KeyboardInterrupt:
        print('\n提前结束，已记录的数据会保存。', flush=True)
    finally:
        rec.close()
        print('SUMMARY', rec.writer.summary(), '->', args.output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run', help='guided recording; the robot is moved only by you')
    p.add_argument('output', help='new directory (must not exist)')
    p.add_argument('--tests', nargs='+', default=['T0', 'T1', 'T2', 'T3', 'T4'],
                   choices=['T0', 'T1', 'T2', 'T3', 'T4', 'INS'],
                   help='INS = real insertions (pre / insert / inserted / extract / post per trial)')
    p.add_argument('--trials', type=int, default=5, help='INS trials')
    p.add_argument('--contact-frame', help="this grasp's contact_frame.json (copied into the recording)")
    p.add_argument('--poses', type=int, default=8, help='T3 static poses')
    p.add_argument('--weight-poses', type=int, default=2, help='T4 arm poses')
    p.add_argument('--hold', type=float, default=5., help='seconds per hold window')
    p.add_argument('--weight-hold', type=float, default=10., help='seconds per T4 hold window')
    p.add_argument('--ros-domain-id', type=int, default=DOMAIN_ID)
    p.add_argument('--note', default='')
    p.set_defaults(fn=cmd_run)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
