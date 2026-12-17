"""Record /tj/info/sdk_feedback to a new directory; read-only, Ctrl+C to stop.

  python3 -m attention_insertion.data.record_sdk_feedback --output DIR [--duration SEC]

Subscribes only; creates no publisher and never touches the SDK.
"""
import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path

from .sdk_feedback_log import FeedbackLogWriter

TOPIC = '/tj/info/sdk_feedback'


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', required=True, help='new directory (must not exist)')
    parser.add_argument('--duration', type=float, default=0., help='seconds; 0 = until Ctrl+C')
    parser.add_argument('--note', default='', help='operator note stored in metadata')
    parser.add_argument('--contact-frame', help="this grasp's contact_frame.json (copied into the recording)")
    parser.add_argument('--manual-topic', default='/omi/sdk04_test/manual_decision',
                        help="also log the 3D mouse commands (Float64MultiArray) to manual.jsonl; '' = off")
    parser.add_argument('--ros-domain-id', type=int, default=115,
                        help='receiver ROS domain (scripts/test_sdk04_spacepilot.sh uses 115)')
    args = parser.parse_args()
    if args.duration < 0:
        parser.error('--duration must be >= 0')
    if args.contact_frame:
        from ..interfaces.sdk_feedback import load_contact_frame
        load_contact_frame(args.contact_frame)

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from std_msgs.msg import String
    rclpy.init(domain_id=args.ros_domain_id)
    node = rclpy.create_node('attention_sdk_feedback_recorder')
    writer = FeedbackLogWriter(args.output, dict(
        schema='attention-sdk-feedback-log-v1', topic=TOPIC, started_unix=time.time(),
        host=socket.gethostname(), ros_domain=args.ros_domain_id,
        code_commit=git_commit(), note=args.note,
        contact_frame=str(Path(args.contact_frame).resolve()) if args.contact_frame else None,
        receive_clock='node ROS clock (system time) at callback'))
    if args.contact_frame:
        (Path(args.output) / 'contact_frame.json').write_bytes(Path(args.contact_frame).read_bytes())
    qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                     history=HistoryPolicy.KEEP_LAST, depth=200)
    node.create_subscription(
        String, TOPIC, lambda msg: writer.write(node.get_clock().now().nanoseconds, msg.data), qos)
    manual_log = None
    if args.manual_topic:
        from std_msgs.msg import Float64MultiArray
        manual_log = open(Path(args.output) / 'manual.jsonl', 'w', encoding='utf-8')
        node.create_subscription(Float64MultiArray, args.manual_topic, lambda msg: manual_log.write(
            json.dumps(dict(receive_ns=node.get_clock().now().nanoseconds, data=list(msg.data))) + '\n'), 50)
    node.create_timer(1.0, writer.flush)
    print(f'RECORDING {TOPIC} -> {args.output}', flush=True)
    deadline = time.monotonic() + args.duration if args.duration else None
    try:
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()
        if manual_log is not None:
            manual_log.close()
        print('SUMMARY', writer.summary(), flush=True)
        if writer.count == 0:
            print(f'WARNING: no messages on {TOPIC}; is the receiver running with sdk_feedback_rate>0?',
                  flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
