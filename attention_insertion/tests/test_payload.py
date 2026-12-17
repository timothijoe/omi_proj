"""Gravity-residual fit and compensation on synthetic torques; offline, no robot."""
import json

import numpy as np
import pytest

from attention_insertion.geometry.corrected_fk import CorrectedArm
from attention_insertion.geometry.frame_transforms import base_pose_of_a
from attention_insertion.geometry.payload import PAYLOAD_SCHEMA, PayloadModel, fit_payload, predicted_torque
from attention_insertion.interfaces.sdk_feedback import a_frame_sample
from attention_insertion.tools import payload_fit

marvin_stereo = pytest.importorskip('marvin_stereo')

TOOL = [5.0, 0.0, 200.0, -180.0, -90.0, 0.0]
Q_HW = np.array([59.763591766, -91.381446838, -28.700092316, -61.240901947, -29.941375732, -15.844331741,
                 47.373355865])
T_E_A = np.array([[0., 0., 1., .020], [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]])
# Residual of a ~0.25 kg model error; gravity is not along BASE z on this robot.
G_TRUE = .25 * 9.80665 * np.array([.3, -.2, -.93]) / np.linalg.norm([.3, -.2, -.93])
C_TRUE = np.array([.012, -.006, -.045])
BETA_TRUE = np.array([.05, -.08, .02, .1, -.03, .01, .02])
DYNA = [1.3, 0., 0., 70., 0., 0., 0., 0., 0., 0.]


@pytest.fixture(scope='module')
def arm():
    return CorrectedArm('left', TOOL, marvin_stereo.StereoRobot())


def poses(arm, n, wrist_deg=40., noise=.003, seed=0, shoulder_deg=10.):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = Q_HW + np.r_[rng.uniform(-shoulder_deg, shoulder_deg, 4), rng.uniform(-wrist_deg, wrist_deg, 3)]
        tau = predicted_torque(arm.jacobian(q), arm.tcp(q)[:3, :3], G_TRUE, C_TRUE, BETA_TRUE)
        out.append(dict(q_deg=q.tolist(), ext_torque=(tau + rng.normal(0, noise, 7)).tolist()))
    return out


def document(arm, fit):
    return dict(schema=PAYLOAD_SCHEMA, arm='left', tool_xyzabc=TOOL, controller_tool_dyna=DYNA, fit=fit)


def test_fit_recovers_force_com_and_offsets(arm):
    fit = fit_payload(poses(arm, 12), arm)
    assert fit['G_base_n'] == pytest.approx(G_TRUE, abs=.02)
    assert fit['com_tcp_m'] == pytest.approx(C_TRUE, abs=.003)
    assert fit['joint_offset_nm'] == pytest.approx(BETA_TRUE, abs=.02)
    assert fit['mass_residual_kg'] == pytest.approx(.25, abs=.003)
    assert fit['rms_after_nm'] < .005 < fit['rms_offsets_only_nm']
    assert fit['gravity_direction_span_deg'] > 45


def test_small_orientation_change_is_reported(arm):
    fit = fit_payload(poses(arm, 12, wrist_deg=3., shoulder_deg=2.), arm)
    assert fit['gravity_direction_span_deg'] < 15


def test_compensated_sample_returns_only_contact_wrench(arm):
    model = PayloadModel(document(arm, fit_payload(poses(arm, 12), arm)), arm)
    contact = dict(T_E_A=T_E_A, tcp=dict(calib_mode='measure', tool_xyzabc=TOOL))
    q = Q_HW + np.r_[3., -2., 4., 1., 15., -10., 20.]
    J, T_B_E = arm.jacobian(q), arm.tcp(q)
    T_B_A = base_pose_of_a(T_B_E, T_E_A)
    F_b = T_B_A[:3, :3] @ [0., 0., -4.]
    contact_tau = J.T @ np.r_[F_b, np.cross(T_B_A[:3, 3] - T_B_E[:3, 3], F_b)]
    gravity_tau = predicted_torque(J, T_B_E[:3, :3], G_TRUE, C_TRUE, BETA_TRUE)
    msg = dict(schema='omi-sdk04-feedback-v1', q_deg=q.tolist(), ext_torque=(contact_tau + gravity_tau).tolist(),
               calib_mode='measure', tool_xyzabc=TOOL, controller_tool=dict(tool_dyna=DYNA))
    raw = a_frame_sample(msg, contact, arm)
    assert not raw['payload_compensated'] and abs(raw['wrench_a'][2] + 4) > .5
    sample = a_frame_sample(msg, contact, arm, model)
    assert sample['valid'] and sample['payload_compensated']
    assert sample['wrench_a'] == pytest.approx([0., 0., -4., 0., 0., 0.], abs=.1)
    # Tare in free space at this pose takes out what the fit left.
    model.tare([(q.tolist(), (gravity_tau + .02).tolist())])
    assert a_frame_sample(msg, contact, arm, model)['wrench_a'][2] == pytest.approx(-4 - 0., abs=.5)
    changed = dict(msg, controller_tool=dict(tool_dyna=[1.0] + DYNA[1:]))
    assert a_frame_sample(changed, contact, arm, model)['reason'] == 'controller_tool_dyna_changed_since_payload_fit'
    with pytest.raises(ValueError, match='another arm or TCP'):
        PayloadModel(dict(document(arm, model.document['fit']), tool_xyzabc=[0.] * 6), arm)


def test_tare_zeroes_free_space_wrench(arm):
    model = PayloadModel(document(arm, fit_payload(poses(arm, 12), arm)), arm)
    q = Q_HW + 5.
    tau = predicted_torque(arm.jacobian(q), arm.tcp(q)[:3, :3], G_TRUE, C_TRUE, BETA_TRUE) + .03
    model.tare([(q.tolist(), tau.tolist())] * 3)
    assert model.compensate(q, tau) == pytest.approx(np.zeros(7), abs=1e-9)


def test_cli_record_files_to_payload_document(arm, tmp_path):
    for i, p in enumerate(poses(arm, 10)):
        snap = dict(p, schema=payload_fit.POSE_SCHEMA, arm='left', spread_deg=0., qd_max_abs=0.,
                    tcp=dict(calib_mode='measure', tool_xyzabc=TOOL), controller_tool=dict(tool_dyna=DYNA))
        (tmp_path / f'pose_{i:03d}.json').write_text(json.dumps(snap))
    out = tmp_path / 'payload.json'
    payload_fit.main(['fit', str(tmp_path), '--output', str(out)])
    doc = json.loads(out.read_text())
    assert doc['schema'] == PAYLOAD_SCHEMA and doc['controller_tool_dyna'] == DYNA and not doc['warnings']
    PayloadModel(doc, arm)
    with pytest.raises(SystemExit, match='receiver TCP'):
        payload_fit.main(['fit', str(tmp_path), '--tool-xyzabc', '0', '0', '0', '0', '0', '0'])


def test_record_refuses_motion():
    assert 'moved' in payload_fit.check_static(dict(ext_torque=[0.] * 7, spread_deg=.1))
    assert 'velocity' in payload_fit.check_static(dict(ext_torque=[0.] * 7, spread_deg=0., qd_max_abs=1.))
    assert payload_fit.check_static(dict(ext_torque=None, spread_deg=0.)) == 'no joint torque in the feedback'
