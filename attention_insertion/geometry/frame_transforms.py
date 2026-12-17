"""Express end-effector quantities at the contact frame A.

E is the SDK TCP used by the receiver (same point as /tj/info/eef_left and the
Jacobian), B is SDK BASE. T_E_A places A in E. Wrenches are [F N, T N·m].
"""
import numpy as np

from .se3 import as_transform


def _wrench(value):
    w = np.asarray(value, dtype=float)
    if w.shape != (6,) or not np.isfinite(w).all():
        raise ValueError('expected a finite six-vector wrench')
    return w


def shift_wrench(wrench, R_target_source, r_source):
    """Same physical load, reference point moved by r_source, axes rotated to target.

    wrench: [F, T] about the source point in source axes.
    r_source: target point minus source point, in source axes (metres).
    Returns [R F, R (T - r x F)].
    """
    w = _wrench(wrench)
    R = np.asarray(R_target_source, dtype=float)
    r = np.asarray(r_source, dtype=float)
    force, torque = w[:3], w[3:]
    return np.r_[R @ force, R @ (torque - np.cross(r, force))]


def tcp_base_wrench_to_a(wrench_tcp_base, T_B_E, T_E_A):
    """SDK wrench (about TCP, BASE axes) -> wrench about A in A axes.

    Equivalent to the plan's F_A = R_AE F_E, T_A = R_AE (T_E - r_E x F_E)
    after first rotating BASE axes into E.
    """
    T_B_E, T_E_A = as_transform(T_B_E), as_transform(T_E_A)
    R_B_E = T_B_E[:3, :3]
    w_e = shift_wrench(wrench_tcp_base, R_B_E.T, np.zeros(3))
    return shift_wrench(w_e, T_E_A[:3, :3].T, T_E_A[:3, 3])


def base_pose_of_a(T_B_E, T_E_A):
    return as_transform(T_B_E) @ as_transform(T_E_A)


def tcp_twist_base(jacobian, qd_deg_s):
    """TCP twist [v m/s, w rad/s] in BASE axes from the SDK Jacobian and joint speeds."""
    J = np.asarray(jacobian, dtype=float)
    qd = np.radians(np.asarray(qd_deg_s, dtype=float))
    if J.shape != (6, 7) or qd.shape != (7,) or not (np.isfinite(J).all() and np.isfinite(qd).all()):
        raise ValueError('expected a finite 6x7 Jacobian and seven joint speeds')
    return J @ qd


def tcp_base_twist_to_a(twist_tcp_base, T_B_E, T_E_A):
    """Velocity of the point A (rigid with E) and the angular velocity, both in A axes.

    Plan: v_A = R_AE (v_E + w_E x r_E), w_A = R_AE w_E.
    """
    T_B_E, T_E_A = as_transform(T_B_E), as_transform(T_E_A)
    xi = np.asarray(twist_tcp_base, dtype=float)
    R_E_B = T_B_E[:3, :3].T
    v_e, w_e = R_E_B @ xi[:3], R_E_B @ xi[3:]
    R_A_E, r_e = T_E_A[:3, :3].T, T_E_A[:3, 3]
    return np.r_[R_A_E @ (v_e + np.cross(w_e, r_e)), R_A_E @ w_e]
