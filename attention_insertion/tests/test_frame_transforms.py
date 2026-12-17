"""Pure geometry checks for contact-frame wrench conversion; no ROS or SDK."""
import json
from pathlib import Path

import numpy as np
import pytest

from attention_insertion.geometry.frame_transforms import (
    base_pose_of_a, shift_wrench, tcp_base_wrench_to_a)
from attention_insertion.geometry.se3 import inverse, sdk_xyzabc_to_transform
from attention_insertion.interfaces.sdk_feedback import a_frame_sample, load_contact_frame

EXAMPLE = Path(__file__).resolve().parents[1] / 'configs/contact_frame.example.json'


def random_transform(rng):
    v = np.r_[rng.uniform(-300, 300, 3), rng.uniform(-170, 170, 3)]
    return sdk_xyzabc_to_transform(v)


def test_inverse_round_trip():
    rng = np.random.default_rng(0)
    T = random_transform(rng)
    assert inverse(T) @ T == pytest.approx(np.eye(4))
    assert T @ inverse(T) == pytest.approx(np.eye(4))


def test_force_through_a_has_zero_torque_at_a():
    rng = np.random.default_rng(1)
    T_B_E, T_E_A = random_transform(rng), random_transform(rng)
    T_B_A = base_pose_of_a(T_B_E, T_E_A)
    force_b = np.array([3., -1., 2.])
    # A pure force applied at A, expressed about the TCP in BASE axes.
    lever_b = T_B_A[:3, 3] - T_B_E[:3, 3]
    wrench_tcp_base = np.r_[force_b, np.cross(lever_b, force_b)]
    w_a = tcp_base_wrench_to_a(wrench_tcp_base, T_B_E, T_E_A)
    assert w_a[3:] == pytest.approx(np.zeros(3), abs=1e-9)
    assert w_a[:3] == pytest.approx(T_B_A[:3, :3].T @ force_b)


def test_matches_plan_formula_in_e_frame():
    rng = np.random.default_rng(2)
    T_B_E, T_E_A = random_transform(rng), random_transform(rng)
    w_b = rng.normal(size=6)
    R_BE, R_EA, r_E = T_B_E[:3, :3], T_E_A[:3, :3], T_E_A[:3, 3]
    F_E, T_E = R_BE.T @ w_b[:3], R_BE.T @ w_b[3:]
    expected = np.r_[R_EA.T @ F_E, R_EA.T @ (T_E - np.cross(r_E, F_E))]
    assert tcp_base_wrench_to_a(w_b, T_B_E, T_E_A) == pytest.approx(expected)


def test_identity_contact_frame_only_rotates_axes():
    rng = np.random.default_rng(3)
    T_B_E = random_transform(rng)
    w_b = rng.normal(size=6)
    w_a = tcp_base_wrench_to_a(w_b, T_B_E, np.eye(4))
    R = T_B_E[:3, :3].T
    assert w_a == pytest.approx(np.r_[R @ w_b[:3], R @ w_b[3:]])


def test_shift_rejects_bad_wrench():
    with pytest.raises(ValueError):
        shift_wrench([0.] * 5, np.eye(3), np.zeros(3))


def feedback(**overrides):
    pose_mm = sdk_xyzabc_to_transform([100., 200., 300., 10., 20., 30.])
    pose_mm[:3, 3] *= 1000.
    msg = dict(schema='omi-sdk04-feedback-v1', valid=True, reason='ok', host_ns=1, rt_frame=7,
               wrench_sign='sdk_external_torque_estimate_unverified',
               wrench_tcp_base=[1., 2., 3., .1, .2, .3], tcp_pose=pose_mm.tolist(),
               calib_mode='measure', tool_xyzabc=[5.0, 0.0, 200.0, -180.0, -90.0, 0.0])
    msg.update(overrides)
    return msg


def test_sample_uses_contact_file_and_checks_tcp():
    contact = load_contact_frame(EXAMPLE)
    sample = a_frame_sample(feedback(), contact)
    assert sample['valid'] and sample['rt_frame'] == 7 and len(sample['wrench_a']) == 6
    assert np.asarray(sample['T_B_A'])[:3, 3] == pytest.approx([.1, .2, .3])
    assert a_frame_sample(feedback(tool_xyzabc=[0.] * 6), contact)['reason'] == 'tcp_mismatch_with_contact_frame'
    bad = a_frame_sample(feedback(valid=False, reason='ill_conditioned_jacobian'), contact)
    assert not bad['valid'] and 'ill_conditioned' in bad['reason'] and 'wrench_a' not in bad


def test_contact_file_must_name_its_tcp(tmp_path):
    data = json.loads(EXAMPLE.read_text())
    del data['tcp']
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='TCP'):
        load_contact_frame(path)


def test_sample_adds_velocity_and_reference_when_available():
    contact = load_contact_frame(EXAMPLE)
    J = np.zeros((6, 7)); J[0, 0] = 1.  # joint 1 at 1 rad/s -> TCP vx = 1 m/s
    qd = [np.degrees(1.)] + [0.] * 6
    msg = feedback(jacobian=J.tolist(), qd=qd, reference_tcp_pose=feedback()['tcp_pose'])
    sample = a_frame_sample(msg, contact)
    R = np.asarray(sample['T_B_A'])[:3, :3]
    assert sample['twist_a'] == pytest.approx(np.r_[R.T @ [1., 0., 0.], 0., 0., 0.])
    assert np.asarray(sample['T_B_A_ref']) == pytest.approx(np.asarray(sample['T_B_A']))
    assert a_frame_sample(feedback(), contact)['twist_a'] is None
