"""Manual contact-frame construction; offline, no ROS."""
import json

import numpy as np
import pytest

from attention_insertion.annotation.contact_frame import (
    DEFAULT_TOOL_XYZABC, contact_transform, frame_from_axis, insertion_axis_in_tcp)
from attention_insertion.annotation.make_contact_frame import main
from attention_insertion.data.sdk_feedback_log import FeedbackLogWriter
from attention_insertion.geometry.se3 import as_transform, sdk_xyzabc_to_transform
from attention_insertion.interfaces.sdk_feedback import load_contact_frame


def test_default_is_tcp_axes_with_offset():
    T = contact_transform([1., 2., 15.], [0., 0., 1.])
    assert T[:3, :3] == pytest.approx(np.eye(3)) and T[:3, 3] == pytest.approx([.001, .002, .015])


def test_tilted_axis_is_proper_and_keeps_z():
    z = np.array([0., .3, 1.]) / np.linalg.norm([0., .3, 1.])
    T = frame_from_axis([0., 0., 0.], z)
    as_transform(T)
    assert T[:3, 2] == pytest.approx(z) and T[1, 0] == pytest.approx(0.)


def test_hint_parallel_to_z_falls_back():
    T = frame_from_axis([0., 0., 0.], [1., 0., 0.])
    as_transform(T)
    assert T[:3, 0] == pytest.approx([0., 1., 0.])


def test_flange_measurement_matches_tcp_measurement():
    T_F_E = sdk_xyzabc_to_transform(DEFAULT_TOOL_XYZABC)
    T_E_A = contact_transform([3., -2., 10.], [0., 0., 1.])
    T_F_A = T_F_E @ T_E_A
    again = contact_transform(T_F_A[:3, 3] * 1000, T_F_A[:3, 2], measured_in='flange')
    assert again == pytest.approx(T_E_A, abs=1e-9)


def test_insertion_axis_from_poses():
    T0 = sdk_xyzabc_to_transform([0., 0., 0., 0., 90., 0.]); T0[:3, 3] = [100., 0., 0.]
    T1 = T0.copy(); T1[:3, 3] += T0[:3, :3] @ np.array([0., 0., 8.])
    axis, travel = insertion_axis_in_tcp(T0, T1)
    assert axis == pytest.approx([0., 0., 1.]) and travel == pytest.approx(8.)
    with pytest.raises(ValueError):
        insertion_axis_in_tcp(T0, T0)


def test_cli_writes_loadable_file_and_refuses_overwrite(tmp_path, capsys):
    out = tmp_path / 'grasp.json'
    main(['manual', '--position-mm', '0', '0', '15', '--z-axis', '0', '0', '1', '--output', str(out), '--grasp-id', 'g1'])
    contact = load_contact_frame(out)
    assert contact['T_E_A'][2, 3] == pytest.approx(.015) and contact['grasp_id'] == 'g1'
    assert contact['tcp']['tool_xyzabc'] == DEFAULT_TOOL_XYZABC
    with pytest.raises(FileExistsError):
        main(['manual', '--position-mm', '0', '0', '15', '--z-axis', '0', '0', '1', '--output', str(out)])
    main(['show', str(out)])
    assert json.loads(capsys.readouterr().out.split('WROTE')[0])['origin_in_tcp_mm'] == [0., 0., 15.]


def test_cli_axis_from_log(tmp_path):
    log = tmp_path / 'ep'
    w = FeedbackLogWriter(log, {})
    for ns, z in ((1, 0.), (2, 10.)):
        pose = np.eye(4); pose[:3, 3] = [0., 0., z]
        w.write(ns, json.dumps(dict(tcp_pose=pose.tolist(), valid=True)))
    w.close()
    out = tmp_path / 'a.json'
    main(['axis-from-log', '--log', str(log), '--start-ns', '1', '--end-ns', '2',
          '--position-mm', '0', '0', '5', '--output', str(out)])
    assert load_contact_frame(out)['T_E_A'][:3, 2] == pytest.approx([0., 0., 1.])
