"""Adapter for the receiver's /tj/info/sdk_feedback JSON and the T_E_A file.

Only parses and converts; never connects to the SDK or sends commands.
"""
import json
from pathlib import Path

import numpy as np

from ..geometry.frame_transforms import (base_pose_of_a, tcp_base_twist_to_a, tcp_base_wrench_to_a,
                                         tcp_twist_base)
from ..geometry.corrected_fk import POSE_MODEL, wrench_from_joint_torque
from ..geometry.se3 import as_transform, mm_to_m

FEEDBACK_SCHEMA = 'omi-sdk04-feedback-v1'
CONTACT_SCHEMA = 'attention-contact-frame-v1'


def load_contact_frame(path):
    """T_E_A file: {schema, T_E_A (4x4, metres), tcp: {calib_mode, tool_xyzabc}, source, ...}.

    The tcp block names which E the transform belongs to; a different receiver
    TCP makes the file invalid rather than silently reinterpreting it.
    """
    data = json.loads(Path(path).read_text())
    if data.get('schema') != CONTACT_SCHEMA:
        raise ValueError('unsupported contact-frame schema')
    tcp = data.get('tcp') or {}
    if tcp.get('calib_mode') not in ('identity', 'measure') or len(tcp.get('tool_xyzabc', [])) != 6:
        raise ValueError('contact frame must name the receiver TCP it was measured against')
    return dict(data, T_E_A=as_transform(data['T_E_A']))


def same_tcp(contact, feedback, tolerance=1e-6):
    tcp = contact['tcp']
    return (feedback.get('calib_mode') == tcp['calib_mode'] and
            np.allclose(feedback.get('tool_xyzabc', []), tcp['tool_xyzabc'], atol=tolerance))


def a_frame_sample(feedback, contact, arm_model=None, payload=None, friction=None, *, raw_joint_torque=None):
    """One feedback message -> A-frame wrench/pose sample, with an explicit validity reason.

    arm_model (geometry.corrected_fk.CorrectedArm) recomputes pose, reference
    pose, Jacobian, wrench and velocity from the raw joints and joint torques in
    the message; without it the receiver's nominal SDK FK/Jacobian are used.
    payload (geometry.payload.PayloadModel, needs arm_model) subtracts the
    fitted gripper + module gravity residual and its tare before the wrench solve.
    friction (geometry.joint_friction.FrictionCompensator, needs arm_model) is
    stateful: pass every message in arrival order. It subtracts the joint friction
    and sets force_trusted / untrusted_reasons (motion start/stop, tracking error).
    With raw_joint_torque, also solve the uncompensated wrench at the same pose
    and Jacobian for the observation audit.
    """
    if raw_joint_torque is not None and arm_model is None:
        raise ValueError('raw joint torque conversion requires the corrected arm model')
    if feedback.get('schema') != FEEDBACK_SCHEMA:
        return dict(valid=False, reason='unsupported_feedback_schema')
    base = dict(host_ns=feedback.get('host_ns'), rt_frame=feedback.get('rt_frame'),
                wrench_sign=feedback.get('wrench_sign'),
                pose_model='sdk_nominal_fk' if arm_model is None else POSE_MODEL)
    if not same_tcp(contact, feedback):
        return dict(base, valid=False, reason='tcp_mismatch_with_contact_frame')
    if (payload is not None or friction is not None) and arm_model is None:
        raise ValueError('payload/friction compensation needs the corrected arm model')
    if arm_model is not None:
        return _corrected_sample(base, feedback, contact['T_E_A'], arm_model, payload, friction, raw_joint_torque)
    if not feedback.get('valid'):
        return dict(base, valid=False, reason='feedback:' + str(feedback.get('reason')))
    T_B_E = mm_to_m(feedback['tcp_pose'])
    T_E_A = contact['T_E_A']
    sample = dict(base, valid=True, reason='ok', frame='attention_a',
                  wrench_a=tcp_base_wrench_to_a(feedback['wrench_tcp_base'], T_B_E, T_E_A).tolist(),
                  T_B_A=base_pose_of_a(T_B_E, T_E_A).tolist(), twist_a=None, T_B_A_ref=None)
    # Velocity and reference pose are optional extras; their absence never hides the wrench.
    if feedback.get('jacobian') is not None and feedback.get('qd') is not None:
        twist = tcp_twist_base(feedback['jacobian'], feedback['qd'])
        sample['twist_a'] = tcp_base_twist_to_a(twist, T_B_E, T_E_A).tolist()
    if feedback.get('reference_tcp_pose') is not None:
        sample['T_B_A_ref'] = base_pose_of_a(mm_to_m(feedback['reference_tcp_pose']), T_E_A).tolist()
    return sample


def _corrected_sample(base, feedback, T_E_A, arm, payload=None, friction=None, raw_joint_torque=None):
    if not np.allclose(arm.tool_xyzabc, feedback.get('tool_xyzabc', []), atol=1e-6):
        return dict(base, valid=False, reason='tcp_mismatch_with_arm_model')
    q, tau = feedback.get('q_deg'), feedback.get('ext_torque')
    if q is None or tau is None:
        return dict(base, valid=False, reason='feedback:' + str(feedback.get('reason', 'no_joint_data')))
    base = dict(base, payload_compensated=payload is not None, friction_compensated=friction is not None)
    if friction is not None:
        tau_f, state = friction.step(q, feedback.get('qd') or [0.] * 7, feedback.get('host_ns') or 0,
                                     feedback.get('reference_joint_deg'))
        tau = np.asarray(tau, float) - tau_f
        base = dict(base, force_trusted=not state['untrusted_reasons'], untrusted_reasons=state['untrusted_reasons'],
                    tracking_error_deg=state['tracking_error_deg'])
    T_B_E, J = arm.tcp(q), arm.jacobian(q)
    if payload is not None:
        if payload.controller_tool_matches(feedback.get('controller_tool')) is False:
            return dict(base, valid=False, reason='controller_tool_dyna_changed_since_payload_fit')
        tau = payload.compensate(q, tau, J)
    wrench, details = wrench_from_joint_torque(J, tau)
    sample = dict(base, valid=wrench is not None, reason=details.pop('reason'), frame='attention_a',
                  **details, T_B_A=base_pose_of_a(T_B_E, T_E_A).tolist(), twist_a=None, T_B_A_ref=None)
    if wrench is not None:
        sample['wrench_a'] = tcp_base_wrench_to_a(wrench, T_B_E, T_E_A).tolist()
    if raw_joint_torque is not None:
        raw_wrench, _ = wrench_from_joint_torque(J, raw_joint_torque)
        sample['raw_wrench_a'] = (None if raw_wrench is None else
                                  tcp_base_wrench_to_a(raw_wrench, T_B_E, T_E_A).tolist())
    if feedback.get('qd') is not None:
        sample['twist_a'] = tcp_base_twist_to_a(J @ np.radians(feedback['qd']), T_B_E, T_E_A).tolist()
    if feedback.get('reference_joint_deg') is not None:
        sample['T_B_A_ref'] = base_pose_of_a(arm.tcp(feedback['reference_joint_deg']), T_E_A).tolist()
    return sample
