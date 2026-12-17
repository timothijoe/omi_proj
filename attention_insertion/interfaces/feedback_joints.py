"""Joint snapshots from the receiver's /tj/info/sdk_feedback, so teleop can keep running.

The controller accepts one SDK link, so while the receiver runs a read-only SDK
link is refused; the receiver already publishes raw joints from each RT frame.
Only subscribes; creates no publisher and never touches the SDK.
"""
import json
import time

from .sdk_feedback import FEEDBACK_SCHEMA

TOPIC = '/tj/info/sdk_feedback'
RECEIVER_ARM = dict(left='A', right='B')
DOMAIN_ID = 115  # scripts/test_sdk04_spacepilot.sh


def joint_record(message, arm):
    """(rt_frame, q_deg, tcp) from one feedback dict, or (None, reason)."""
    if message.get('schema') != FEEDBACK_SCHEMA:
        return None, 'unsupported_feedback_schema'
    if message.get('arm') != RECEIVER_ARM[arm]:
        return None, f'receiver arm {message.get("arm")} is not {arm}'
    q, frame = message.get('q_deg'), message.get('rt_frame')
    if q is None or len(q) != 7 or frame is None:
        return None, 'feedback:' + str(message.get('reason'))
    return dict(rt_frame=int(frame), q_deg=[float(v) for v in q], host_ns=message.get('host_ns'),
                ext_torque=message.get('ext_torque'), qd=message.get('qd'),
                controller_tool=message.get('controller_tool'),
                tcp=dict(calib_mode=message.get('calib_mode'), tool_xyzabc=message.get('tool_xyzabc'))), 'ok'


def snapshot_from(records, arm, samples):
    """Average of the first `samples` records with advancing RT frames (same shape as ReadonlyLink.snapshot)."""
    kept, last = [], None
    for record in records:
        # rt_frame wraps to 0 at 1e6; a large backwards jump is a wrap, not an old frame
        if last is None or record['rt_frame'] > last or last - record['rt_frame'] > 500_000:
            kept.append(record)
            last = record['rt_frame']
        if len(kept) == samples:
            break
    if len(kept) < samples:
        raise RuntimeError(f'only {len(kept)} advancing feedback frames on {TOPIC}')
    tcps = {json.dumps(r['tcp'], sort_keys=True) for r in kept}
    if len(tcps) != 1:
        raise RuntimeError('receiver TCP changed during the snapshot')
    joints = [r['q_deg'] for r in kept]
    spread = max(max(col) - min(col) for col in zip(*joints))
    snap = dict(q_deg=[sum(col) / len(col) for col in zip(*joints)], rt_frames=[r['rt_frame'] for r in kept],
                host_ns=[r['host_ns'] for r in kept], spread_deg=spread, tcp=kept[0]['tcp'], arm=arm,
                controller_tool=kept[-1]['controller_tool'], source='receiver_sdk_feedback')
    return dict(snap, **torque_stats(kept))


def torque_stats(records):
    """Mean/std joint torque and max |qd| when every record has them (else None)."""
    out = dict(ext_torque=None, ext_torque_std=None, qd_max_abs=None)
    if all(r.get('ext_torque') is not None for r in records):
        tau = [r['ext_torque'] for r in records]
        mean = [sum(col) / len(col) for col in zip(*tau)]
        out.update(ext_torque=mean, ext_torque_std=[(sum((v - m) ** 2 for v in col) / len(col)) ** .5
                                                    for col, m in zip(zip(*tau), mean)])
    if all(r.get('qd') is not None for r in records):
        out['qd_max_abs'] = max(abs(v) for r in records for v in r['qd'])
    return out


class FeedbackJoints:
    """Context manager with snapshot(); only frames received after the call are used."""

    def __init__(self, arm='left', domain_id=DOMAIN_ID, topic=TOPIC, timeout=2.):
        import rclpy
        from std_msgs.msg import String
        self.rclpy, self.arm, self.timeout, self.domain_id = rclpy, arm, timeout, domain_id
        self.context = rclpy.Context()
        rclpy.init(context=self.context, domain_id=domain_id)
        self.node = rclpy.create_node('attention_feedback_joints', context=self.context)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.records, self.rejected = [], None
        self.node.create_subscription(String, topic, self._on_message, 50)

    def _on_message(self, msg):
        record, reason = joint_record(json.loads(msg.data), self.arm)
        if record is None:
            self.rejected = reason
        else:
            self.records.append(record)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.node is not None:
            self.executor.shutdown()
            self.node.destroy_node()
            self.rclpy.shutdown(context=self.context)
            self.node = None

    def snapshot(self, samples=5):
        self.records = []
        deadline = time.monotonic() + self.timeout + .02 * samples
        while len(self.records) < samples and time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=.05)
        if len(self.records) < samples:
            hint = (f'last rejected message: {self.rejected}' if self.rejected else
                    f'is the receiver running on ROS domain {self.domain_id}?')
            raise RuntimeError(f'{TOPIC}: got {len(self.records)}/{samples} frames ({hint})')
        return snapshot_from(self.records, self.arm, samples)
