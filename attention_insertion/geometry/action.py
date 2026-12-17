"""A-frame actions <-> receiver commands.

Policy action a_t = [dp (m), drot (rotation vector, rad)] in A's own axes,
applied to A's *reference* pose (never the measured pose):
    T_B_A_ref(t+1) = T_B_A_ref(t) · exp(a_t)
    T_B_E_ref(t+1) = T_B_A_ref(t+1) · T_E_A^-1
The receiver (delta_frame=base) takes per-period [dx,dy,dz mm, A,B,C deg]:
TCP translation in BASE axes and R_target = R_delta · R_current about the TCP.
"""
import numpy as np

from .se3 import as_transform, inverse, sdk_abc_from_rotation, se3_exp, se3_log


def step_a_reference(T_B_A_ref, action_a):
    return as_transform(T_B_A_ref) @ se3_exp(action_a)


def tcp_reference_from_a(T_B_A_ref, T_E_A):
    return as_transform(T_B_A_ref) @ inverse(T_E_A)


def receiver_command(T_B_E_from, T_B_E_to):
    """Receiver base-frame increment that moves the TCP reference from one pose to another.

    Poses in metres. Endpoint is exact; the receiver spreads the step over its
    200 Hz ticks, so a rotation about A is followed only to first order between
    endpoints (negligible at the ≤2° per-step limits).
    """
    T0, T1 = as_transform(T_B_E_from), as_transform(T_B_E_to)
    dp_mm = (T1[:3, 3] - T0[:3, 3]) * 1000.
    R_delta = T1[:3, :3] @ T0[:3, :3].T
    return np.r_[dp_mm, sdk_abc_from_rotation(R_delta)]


def a_action_to_receiver_command(T_B_E_ref, T_E_A, action_a):
    """One A-frame action at the current TCP reference -> (command, next TCP reference)."""
    T_B_A_ref = as_transform(T_B_E_ref) @ as_transform(T_E_A)
    T_next = tcp_reference_from_a(step_a_reference(T_B_A_ref, action_a), T_E_A)
    return receiver_command(T_B_E_ref, T_next), T_next


def a_action_between(T_B_A_from, T_B_A_to):
    """Exact inverse of step_a_reference: action label from two A reference poses."""
    return se3_log(inverse(T_B_A_from) @ as_transform(T_B_A_to))
