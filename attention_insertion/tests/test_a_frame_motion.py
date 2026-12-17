"""A-frame pose, velocity and action conversion; offline, no ROS."""
import numpy as np
import pytest

from attention_insertion.geometry.action import (
    a_action_between, a_action_to_receiver_command, step_a_reference, tcp_reference_from_a)
from attention_insertion.geometry.frame_transforms import base_pose_of_a, tcp_base_twist_to_a
from attention_insertion.geometry.se3 import (
    inverse, sdk_abc_from_rotation, sdk_xyzabc_to_transform, se3_exp, se3_log, so3_exp, so3_log)

# Placeholder A: module head ~20 mm beyond the TCP along TCP x, z = TCP x.
T_E_A = np.array([[0., 0., 1., .020], [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]])


def pose(rng):
    return sdk_xyzabc_to_transform(np.r_[rng.uniform(-400, 400, 3), rng.uniform(-170, 170, 3)])


@pytest.mark.parametrize('angle', [0., 1e-6, .3, 2.5, np.pi - 1e-8])
def test_so3_and_se3_round_trip(angle):
    axis = np.array([.2, -.5, .84]) / np.linalg.norm([.2, -.5, .84])
    w = axis * angle
    assert so3_exp(so3_log(so3_exp(w))) == pytest.approx(so3_exp(w), abs=1e-6)
    xi = np.r_[.01, -.02, .03, w]
    if angle < 3.:
        assert se3_log(se3_exp(xi)) == pytest.approx(xi, abs=1e-9)


def test_sdk_abc_inverts_xyzabc():
    for abc in ([10., 20., 30.], [-170., 45., 5.], [0., -80., 120.]):
        R = sdk_xyzabc_to_transform([0., 0., 0., *abc])[:3, :3]
        assert sdk_abc_from_rotation(R) == pytest.approx(abc)


def test_a_velocity_matches_numerical_derivative():
    rng = np.random.default_rng(4)
    T0 = pose(rng)
    twist_body = np.array([.05, -.02, .03, .4, -.3, .2])  # TCP body twist
    dt = 1e-6
    T1 = T0 @ se3_exp(twist_body * dt)
    R = T0[:3, :3]
    twist_base = np.r_[R @ twist_body[:3], R @ twist_body[3:]]
    A0, A1 = base_pose_of_a(T0, T_E_A), base_pose_of_a(T1, T_E_A)
    v_num = A0[:3, :3].T @ (A1[:3, 3] - A0[:3, 3]) / dt
    w_num = so3_log(A0[:3, :3].T @ A1[:3, :3]) / dt
    assert tcp_base_twist_to_a(twist_base, T0, T_E_A) == pytest.approx(np.r_[v_num, w_num], rel=1e-4, abs=1e-6)


def test_action_integration_restores_a_reference():
    rng = np.random.default_rng(5)
    T_B_E = pose(rng)
    a = np.array([.001, -.0005, .002, .01, -.02, .015])
    command, T_next = a_action_to_receiver_command(T_B_E, T_E_A, a)
    A_ref = step_a_reference(base_pose_of_a(T_B_E, T_E_A), a)
    assert tcp_reference_from_a(A_ref, T_E_A) == pytest.approx(T_next)
    assert base_pose_of_a(T_next, T_E_A) == pytest.approx(A_ref)
    assert a_action_between(base_pose_of_a(T_B_E, T_E_A), A_ref) == pytest.approx(a, abs=1e-12)


def test_receiver_semantics_reach_the_target():
    rng = np.random.default_rng(6)
    T_B_E = pose(rng)
    command, T_next = a_action_to_receiver_command(T_B_E, T_E_A, [.001, 0., .002, .02, .01, -.01])
    # Receiver, delta_frame=base: p += d (mm), R = R(ABC) · R.
    R_delta = sdk_xyzabc_to_transform([0., 0., 0., *command[3:]])[:3, :3]
    assert R_delta @ T_B_E[:3, :3] == pytest.approx(T_next[:3, :3])
    assert T_B_E[:3, 3] + command[:3] / 1000. == pytest.approx(T_next[:3, 3])


def test_pure_rotation_about_a_moves_tcp_but_not_a():
    rng = np.random.default_rng(7)
    T_B_E = pose(rng)
    command, T_next = a_action_to_receiver_command(T_B_E, T_E_A, [0., 0., 0., .03, 0., 0.])
    assert base_pose_of_a(T_next, T_E_A)[:3, 3] == pytest.approx(base_pose_of_a(T_B_E, T_E_A)[:3, 3])
    assert np.linalg.norm(command[:3]) > .1  # TCP must translate to keep A fixed (lever ~20 mm)
    assert inverse(T_next) @ T_next == pytest.approx(np.eye(4))
