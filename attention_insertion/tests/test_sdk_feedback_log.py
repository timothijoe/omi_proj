"""Raw feedback log round trip and offline A-frame conversion; no ROS."""
import json
from pathlib import Path

import numpy as np
import pytest

from attention_insertion.data.sdk_feedback_log import FeedbackLogWriter, a_frame_series, read_log
from attention_insertion.interfaces.sdk_feedback import load_contact_frame

EXAMPLE = Path(__file__).resolve().parents[1] / 'configs/contact_frame.example.json'
POSE_MM = [[1., 0., 0., 100.], [0., 1., 0., 200.], [0., 0., 1., 300.], [0., 0., 0., 1.]]


def message(frame, valid=True):
    return json.dumps(dict(schema='omi-sdk04-feedback-v1', valid=valid,
        reason='ok' if valid else 'ill_conditioned_jacobian', host_ns=frame, rt_frame=frame,
        wrench_tcp_base=[1., 2., 3., .1, .2, .3] if valid else None, tcp_pose=POSE_MM,
        calib_mode='measure', tool_xyzabc=[5.0, 0.0, 200.0, -180.0, -90.0, 0.0],
        ext_torque=[.5] * 7))


def test_log_keeps_raw_message_and_converts_offline(tmp_path):
    out = tmp_path / 'ep'
    writer = FeedbackLogWriter(out, dict(note='t'))
    raw = message(1)
    writer.write(1_000_000_000, raw)
    writer.write(1_010_000_000, message(2, valid=False))
    writer.write(1_020_000_000, message(3))
    writer.close()
    records = read_log(out)
    assert records[0]['msg'] == json.loads(raw) and records[0]['receive_ns'] == 1_000_000_000
    meta = json.loads((out / 'sdk_feedback_meta.json').read_text())
    assert meta['summary']['messages'] == 3 and meta['summary']['invalid'] == 1
    assert meta['summary']['rate_hz'] == pytest.approx(100.)
    series = a_frame_series(records, load_contact_frame(EXAMPLE))
    assert series['valid'].tolist() == [True, False, True]
    assert series['wrench_a'][0] == pytest.approx([1., 2., 3., .1, .2, .3])
    assert np.isnan(series['wrench_a'][1]).all() and 'ill_conditioned' in series['reason'][1]
    assert series['rt_frame'].tolist() == [1, 2, 3]


def test_writer_refuses_existing_directory(tmp_path):
    with pytest.raises(FileExistsError):
        FeedbackLogWriter(tmp_path, {})
