"""Joint snapshots from receiver feedback; no robot. The ROS loopback test uses its own domain."""
import json
import threading
import time

import pytest

from attention_insertion.interfaces.feedback_joints import FeedbackJoints, joint_record, snapshot_from

TCP = [5., 0., 200., -180., -90., 0.]


def message(frame, q0=10., arm='A', tool=TCP, **extra):
    return dict(dict(schema='omi-sdk04-feedback-v1', arm=arm, rt_frame=frame, host_ns=frame * 1000,
                     q_deg=[q0 + .001 * frame] + [1.] * 6, calib_mode='measure', tool_xyzabc=tool), **extra)


def test_record_checks_schema_arm_and_joints():
    assert joint_record(message(1), 'left')[1] == 'ok'
    assert 'not right' in joint_record(message(1), 'right')[1]
    assert joint_record(dict(message(1), schema='x'), 'left')[1] == 'unsupported_feedback_schema'
    bad = dict(schema='omi-sdk04-feedback-v1', arm='A', valid=False, reason='feedback_unavailable: x')
    assert joint_record(bad, 'left') == (None, 'feedback:feedback_unavailable: x')


def test_snapshot_averages_advancing_frames_only():
    records = [joint_record(message(f), 'left')[0] for f in (5, 5, 6, 4, 7, 8, 9, 10)]
    snap = snapshot_from(records, 'left', 5)
    assert snap['rt_frames'] == [5, 6, 7, 8, 9]
    assert snap['q_deg'][0] == pytest.approx(10.007)
    assert snap['spread_deg'] == pytest.approx(.004)
    assert snap['tcp'] == dict(calib_mode='measure', tool_xyzabc=TCP)
    with pytest.raises(RuntimeError, match='advancing'):
        snapshot_from(records[:3], 'left', 5)


def test_snapshot_refuses_tcp_change():
    records = [joint_record(message(f, tool=TCP if f < 3 else [0.] * 6), 'left')[0] for f in range(1, 6)]
    with pytest.raises(RuntimeError, match='TCP changed'):
        snapshot_from(records, 'left', 5)


def test_ros_loopback():
    rclpy = pytest.importorskip('rclpy')
    from std_msgs.msg import String
    domain = 201
    context = rclpy.Context()
    rclpy.init(context=context, domain_id=domain)
    node = rclpy.create_node('fake_receiver_feedback', context=context)
    pub = node.create_publisher(String, '/tj/info/sdk_feedback', 10)
    stop = threading.Event()

    def publish():
        frame = 100
        while not stop.is_set():
            frame += 1
            pub.publish(String(data=json.dumps(message(frame))))
            time.sleep(.01)

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        with FeedbackJoints('left', domain_id=domain, timeout=5.) as joints:
            snap = joints.snapshot()
            assert snap['source'] == 'receiver_sdk_feedback' and len(snap['rt_frames']) == 5
            assert snap['q_deg'][1:] == [1.] * 6
        with FeedbackJoints('right', domain_id=domain, timeout=.5) as joints, \
                pytest.raises(RuntimeError, match='receiver arm A is not right'):
            joints.snapshot()
    finally:
        stop.set()
        thread.join()
        node.destroy_node()
        rclpy.shutdown(context=context)


def test_snapshot_accepts_rt_frame_wrap():
    records = [joint_record(message(f), 'left')[0] for f in (999_998, 999_999, 0, 1, 2)]
    assert snapshot_from(records, 'left', 5)['rt_frames'] == [999_998, 999_999, 0, 1, 2]
