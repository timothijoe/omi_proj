"""Corrected FK wrapper, numerical Jacobian and the corrected A-frame sample; offline."""
import copy

import numpy as np
import pytest

from attention_insertion.geometry.corrected_fk import (
    POSE_MODEL, CorrectedArm, wrench_from_joint_torque)
from attention_insertion.geometry.frame_transforms import base_pose_of_a, tcp_base_wrench_to_a
from attention_insertion.geometry.se3 import sdk_xyzabc_to_transform, se3_exp, so3_log
from attention_insertion.interfaces.sdk_feedback import a_frame_sample

marvin_stereo = pytest.importorskip('marvin_stereo')

# Read-only hardware check 2026-11-03 (local/reports/marvin_vision_20261103): left arm,
# SDK04 local FK with no tool, translation in mm.
Q_HW = [59.763591766, -91.381446838, -28.700092316, -61.240901947, -29.941375732, -15.844331741, 47.373355865]
T_SDK_FLANGE_MM = np.array([[-0.001982942, -0.075680917, 0.997130115, 438.258721909],
                            [-0.993986941, -0.109017786, -0.010251004, 316.996104456],
                            [0.109480723, -0.99115464, -0.075009668, -93.137595551],
                            [0., 0., 0., 1.]])
TOOL = [5.0, 0.0, 200.0, -180.0, -90.0, 0.0]
T_E_A = np.array([[0., 0., 1., .020], [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]])


@pytest.fixture(scope='module')
def model():
    return marvin_stereo.StereoRobot()


@pytest.fixture(scope='module')
def arm(model):
    return CorrectedArm('left', TOOL, model)


def nominal_arm(model):
    nominal = copy.copy(model)
    nominal.fk_correction = copy.deepcopy(model.fk_correction)
    ref = nominal.fk_correction['left']
    ref['corrected_mdh_mm_deg'] = ref['nominal_mdh_mm_deg']
    return CorrectedArm('left', TOOL, nominal)


def test_nominal_rows_reproduce_sdk_fk_on_hardware(model):
    T = nominal_arm(model).flange(Q_HW)
    assert T[:3, 3] * 1000 == pytest.approx(T_SDK_FLANGE_MM[:3, 3], abs=1e-4)
    assert T[:3, :3] == pytest.approx(T_SDK_FLANGE_MM[:3, :3], abs=1e-6)


def test_corrected_pose_is_package_fk_times_tool(arm, model):
    T_F = np.array(model.fk(Q_HW, arm='left', units='m')['T'])
    assert arm.flange(Q_HW) == pytest.approx(T_F)
    assert arm.tcp(Q_HW) == pytest.approx(T_F @ sdk_xyzabc_to_transform(TOOL))
    shift_mm = np.linalg.norm(arm.flange(Q_HW)[:3, 3] - T_SDK_FLANGE_MM[:3, 3] / 1000) * 1000
    assert 1. < shift_mm < 20.  # the correction is real but bounded


def test_jacobian_predicts_small_joint_motion(arm):
    q = np.asarray(Q_HW)
    dq_deg = np.array([.02, -.01, .015, .01, -.02, .01, .005])
    J = arm.jacobian(q)
    # Symmetric displacement cancels the second-order term (~|dq|^2 L ~ 1e-7 m here).
    T0, T1 = arm.tcp(q - dq_deg / 2), arm.tcp(q + dq_deg / 2)
    twist = J @ np.radians(dq_deg)
    assert twist[:3] == pytest.approx(T1[:3, 3] - T0[:3, 3], abs=1e-9)
    assert twist[3:] == pytest.approx(so3_log(T1[:3, :3] @ T0[:3, :3].T), abs=1e-9)


def test_wrench_solver_round_trip_and_rejects_singular(arm):
    J = arm.jacobian(Q_HW)
    w = np.array([3., -2., 5., .2, -.1, .3])
    est, details = wrench_from_joint_torque(J, J.T @ w)
    assert details['reason'] == 'ok' and est == pytest.approx(w)
    J_bad = J.copy()
    J_bad[5] = J_bad[4]
    assert wrench_from_joint_torque(J_bad, J.T @ w)[0] is None


def feedback(q, tau, **extra):
    msg = dict(schema='omi-sdk04-feedback-v1', valid=True, reason='ok', host_ns=1, rt_frame=3,
               q_deg=list(q), qd=[0.] * 7, ext_torque=list(tau), reference_joint_deg=list(q),
               calib_mode='measure', tool_xyzabc=TOOL)
    msg.update(extra)
    return msg


def test_corrected_sample_uses_corrected_pose_and_wrench(arm):
    contact = dict(T_E_A=T_E_A, tcp=dict(calib_mode='measure', tool_xyzabc=TOOL))
    J = arm.jacobian(Q_HW)
    T_B_E = arm.tcp(Q_HW)
    # 4 N pushing along A's -z, applied at A.
    T_B_A = base_pose_of_a(T_B_E, T_E_A)
    F_b = T_B_A[:3, :3] @ [0., 0., -4.]
    w_tcp = np.r_[F_b, np.cross(T_B_A[:3, 3] - T_B_E[:3, 3], F_b)]
    sample = a_frame_sample(feedback(Q_HW, J.T @ w_tcp), contact, arm)
    assert sample['valid'] and sample['pose_model'] == POSE_MODEL
    assert sample['wrench_a'] == pytest.approx([0., 0., -4., 0., 0., 0.], abs=1e-6)
    assert np.asarray(sample['T_B_A']) == pytest.approx(T_B_A)
    assert np.asarray(sample['T_B_A_ref']) == pytest.approx(T_B_A)
    assert sample['twist_a'] == pytest.approx(np.zeros(6))
    # Receiver-side invalid wrench does not matter: we recompute from torques.
    assert a_frame_sample(feedback(Q_HW, J.T @ w_tcp, valid=False, reason='ill_conditioned_jacobian'),
                          contact, arm)['valid']
    assert a_frame_sample(dict(schema='omi-sdk04-feedback-v1', valid=False, reason='feedback_unavailable: x',
                               calib_mode='measure', tool_xyzabc=TOOL), contact, arm)['reason'] \
        == 'feedback:feedback_unavailable: x'


def test_corrected_sample_rejects_other_tcp(arm):
    other = [0., 0., 150., -180., -90., 0.]
    contact = dict(T_E_A=T_E_A, tcp=dict(calib_mode='measure', tool_xyzabc=other))
    sample = a_frame_sample(feedback(Q_HW, [0.] * 7, tool_xyzabc=other), contact, arm)
    assert not sample['valid'] and sample['reason'] == 'tcp_mismatch_with_arm_model'


def test_raw_and_compensated_wrenches_share_one_jacobian(arm, monkeypatch):
    from unittest.mock import Mock
    contact = dict(T_E_A=T_E_A, tcp=dict(calib_mode='measure', tool_xyzabc=TOOL))
    corrected = feedback(Q_HW, np.arange(7) / 4.)
    raw = feedback(Q_HW, np.arange(7) - 2.)
    expected = a_frame_sample(corrected, contact, arm)
    expected_raw = a_frame_sample(raw, contact, arm)['wrench_a']
    jacobian = Mock(wraps=arm.jacobian)
    monkeypatch.setattr(arm, 'jacobian', jacobian)
    combined = a_frame_sample(corrected, contact, arm, raw_joint_torque=raw['ext_torque'])
    assert combined == dict(expected, raw_wrench_a=expected_raw)
    jacobian.assert_called_once_with(Q_HW)
    invalid_raw = a_frame_sample(corrected, contact, arm, raw_joint_torque=[float('nan')] * 7)
    assert invalid_raw == dict(expected, raw_wrench_a=None)


def test_corrected_twist_matches_pose_derivative(arm):
    contact = dict(T_E_A=T_E_A, tcp=dict(calib_mode='measure', tool_xyzabc=TOOL))
    qd = np.array([1., -2., .5, 1.5, -1., 2., .3])  # deg/s
    dt = 1e-4
    sample = a_frame_sample(feedback(Q_HW, [0.] * 7, qd=list(qd)), contact, arm)
    A0 = base_pose_of_a(arm.tcp(Q_HW), T_E_A)
    A1 = base_pose_of_a(arm.tcp(np.asarray(Q_HW) + qd * dt), T_E_A)
    v = A0[:3, :3].T @ (A1[:3, 3] - A0[:3, 3]) / dt
    w = so3_log(A0[:3, :3].T @ A1[:3, :3]) / dt
    assert sample['twist_a'] == pytest.approx(np.r_[v, w], rel=1e-3, abs=1e-7)
    assert se3_exp(np.zeros(6)) == pytest.approx(np.eye(4))
    assert tcp_base_wrench_to_a(np.zeros(6), A0, np.eye(4)) == pytest.approx(np.zeros(6))


@pytest.mark.parametrize('side', ['left', 'right'])
def test_batched_jacobian_matches_package_fk_differences(model, side):
    if side not in model.fk_correction:
        pytest.skip('calibration bundle excludes this arm')
    from_package = CorrectedArm(side, TOOL, model)
    batched = CorrectedArm(side, TOOL)
    for q in (Q_HW, np.zeros(7), np.arange(7) * -12.):
        for step in (1e-6, 1e-4):
            np.testing.assert_allclose(batched.jacobian(q, step), from_package.jacobian(q, step),
                                       atol=3e-10, rtol=1e-9)
