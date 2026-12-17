"""Smoothness metric on synthetic recordings: smooth command, jerky joint."""
import json

import numpy as np
import pytest

from attention_insertion.tools import smoothness


def write(directory, jerk, note):
    directory.mkdir()
    t = np.arange(0, 8, .01)
    speed = np.where((t % 4) < 3, 3., 0.) * np.where((t // 4) % 2 == 0, 1., -1.)   # 3 deg/s strokes
    ref = np.cumsum(speed) * .01
    qd = speed * (1 + jerk * np.sin(2 * np.pi * 5 * t))                         # 5 Hz ripple
    q = np.cumsum(qd) * .01
    with open(directory / 'sdk_feedback.jsonl', 'w') as f:
        for i, ti in enumerate(t):
            msg = dict(q_deg=[q[i]] + [0.] * 6, qd=[qd[i]] + [0.] * 6, reference_joint_deg=[ref[i]] + [0.] * 6)
            f.write(json.dumps(dict(receive_ns=int(ti * 1e9), msg=msg)) + '\n')
    (directory / 'sdk_feedback_meta.json').write_text(json.dumps(dict(note=note)))


def test_measured_ripple_tracks_joint_jerk(tmp_path):
    write(tmp_path / 'smooth', 0., 'smooth')
    write(tmp_path / 'jerky', .4, 'jerky')
    a, b = smoothness.analyse(tmp_path / 'smooth'), smoothness.analyse(tmp_path / 'jerky')
    assert a['strokes'] == b['strokes'] == 2
    assert a['command_ripple'] < .02 and b['command_ripple'] < .02
    assert a['measured_ripple'] < .02
    assert b['measured_ripple'] == pytest.approx(.4 / np.sqrt(2), rel=.1)
    smoothness.main([str(tmp_path / 'smooth'), str(tmp_path / 'jerky')])
