"""Friction model and the protocol analysis on a simulated recording with known truth; no robot."""
import json

import numpy as np
import pytest

from attention_insertion.geometry.frame_transforms import base_pose_of_a
from attention_insertion.geometry.joint_friction import (direction_series, fit_friction, friction_torque,
                                                         position_direction_series, transition_mask)
from attention_insertion.geometry.payload import GRAVITY, predicted_torque
from attention_insertion.interfaces.sdk_feedback import load_contact_frame
from attention_insertion.tools import friction_analysis, friction_protocol

marvin_stereo = pytest.importorskip('marvin_stereo')
from attention_insertion.geometry.corrected_fk import CorrectedArm  # noqa: E402

TOOL = [5.0, 0.0, 200.0, -180.0, -90.0, 0.0]
Q0 = np.array([59.763591766, -91.381446838, -28.700092316, -61.240901947, -29.941375732, -15.844331741,
               47.373355865])
H_TRUE = np.array([-.34, -.37, -.15, -.07, -.03, -.29, -.17])
V_TRUE = np.array([.15, -.14, .06, .04, .10, 0., .06])
G_TRUE = 2.0 * np.array([.3, -.2, -.93]) / np.linalg.norm([.3, -.2, -.93])
C_TRUE = np.array([.010, -.005, -.040])
DT = .01


def test_direction_memory_holds_sign_and_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    qd = np.zeros((2000, 7))
    for j in range(7):
        for k in range(0, 2000, 250):
            qd[k:k + 120, j] = rng.choice([-1, 1]) * rng.uniform(.5, 3)
    s = direction_series(qd, .3)
    assert (s[130:250] == s[119]).all()         # held while still
    tau = s * H_TRUE + qd * V_TRUE + .2 + rng.normal(0, .01, qd.shape)
    p = fit_friction(s, qd, tau)
    assert p['direction_nm'] == pytest.approx(H_TRUE, abs=.01)
    assert p['viscous_nm_per_dps'] == pytest.approx(V_TRUE, abs=.01)
    assert np.std(tau - friction_torque(p, s, qd), 0).max() < .02
    t = np.arange(2000) * DT
    mask = transition_mask(t, s, np.abs(qd).max(1) > .3)
    assert mask[118:125].all() and not mask[200]


class Session:
    """Builds a feedback log and events the way friction_protocol writes them."""

    def __init__(self, arm, contact):
        self.arm, self.T_E_A = arm, contact['T_E_A']
        self.q, self.qd, self.load, self.events, self.q_now = [], [], [], [], Q0.copy()

    def ns(self):
        return 1_000_000_000 + int(round(len(self.q) * DT * 1e9))

    def move(self, target, seconds=1.):
        n = int(seconds / DT)
        rate = (np.asarray(target) - self.q_now) / seconds
        for i in range(1, n + 1):
            self.q.append(self.q_now + rate * i * DT); self.qd.append(rate.copy()); self.load.append(None)
        self.q_now = np.asarray(target, float).copy()

    def hold(self, seconds=2., force=None, **event):
        start = self.ns()
        for _ in range(int(seconds / DT)):
            self.q.append(self.q_now.copy()); self.qd.append(np.zeros(7)); self.load.append(force)
        if event:
            self.events.append(dict(event, kind=event.get('kind', 'hold'), start_ns=start, end_ns=self.ns() - 1,
                                    still=True))

    def write(self, directory, seed=0):
        rng = np.random.default_rng(seed)
        q, qd = np.array(self.q), np.array(self.qd)
        s = position_direction_series(q, .03)      # friction follows position reversals (2026-11-04 data)
        directory.mkdir()
        with open(directory / 'sdk_feedback.jsonl', 'w') as f:
            for i in range(len(q)):
                J, T = self.arm.jacobian(q[i]) if i % 5 == 0 or self.load[i] is not None else J, self.arm.tcp(q[i])
                tau = predicted_torque(J, T[:3, :3], G_TRUE, C_TRUE) + H_TRUE * s[i] + V_TRUE * qd[i] + .1
                if self.load[i] is not None:      # weight hanging at A
                    p_a = base_pose_of_a(T, self.T_E_A)[:3, 3]
                    F = self.load[i]
                    tau = tau + J.T @ np.r_[F, np.cross(p_a - T[:3, 3], F)]
                msg = dict(schema='omi-sdk04-feedback-v1', arm='A', rt_frame=i, q_deg=q[i].tolist(),
                           qd=(qd[i] + rng.normal(0, .02, 7)).tolist(),
                           ext_torque=(tau + rng.normal(0, .01, 7)).tolist(), reference_joint_deg=q[i].tolist(),
                           tool_xyzabc=TOOL, calib_mode='measure',
                           controller_tool=dict(tool_dyna=[1.3, 0, 0, 70, 0, 0, 0, 0, 0, 0]))
                f.write(json.dumps(dict(receive_ns=1_000_000_000 + int(round(i * DT * 1e9)), msg=msg)) + '\n')
        (directory / 'sdk_feedback_meta.json').write_text('{}')
        with open(directory / friction_protocol.EVENTS_NAME, 'w') as f:
            for e in self.events:
                f.write(json.dumps(e) + '\n')


@pytest.fixture(scope='module')
def recording(tmp_path_factory):
    arm = CorrectedArm('left', TOOL, marvin_stereo.StereoRobot())
    contact = load_contact_frame(friction_analysis.DEFAULT_CONTACT)
    rng = np.random.default_rng(1)
    s = Session(arm, contact)
    s.hold(3., test='T0', label='rest')
    for axis in ('x', 'rz'):
        u = rng.uniform(1, 3, 7) * rng.choice([-1, 1], 7)
        s.hold(test='T1', axis=axis, label='origin_start')
        s.move(Q0 + u); s.hold(test='T1', axis=axis, label='plus')
        s.move(Q0); s.hold(test='T1', axis=axis, label='origin_from_plus')
        s.move(Q0 - u); s.hold(test='T1', axis=axis, label='minus')
        s.move(Q0); s.hold(test='T1', axis=axis, label='origin_from_minus')
    start = s.ns()
    for _ in range(2):
        s.move(Q0 + 2, .5); s.hold(.3); s.move(Q0 - 2, 1.); s.hold(.3)
    s.move(Q0, .5)
    s.events.append(dict(test='T2', kind='free', axis='x', speed='fast', label='x_fast', start_ns=start, end_ns=s.ns()))
    for k in range(6):
        pose = Q0 + np.r_[rng.uniform(-10, 10, 4), rng.uniform(-35, 35, 3)]
        u = rng.uniform(.5, 1, 7)
        s.move(pose - 3 * u, 2.); s.move(pose, .5); s.hold(test='T3', pose=k, label='side_a')
        s.move(pose + 2 * u, .5); s.move(pose, .5); s.hold(test='T3', pose=k, label='side_b')
    s.move(Q0, 2.)
    g_dir = G_TRUE / np.linalg.norm(G_TRUE)
    s.hold(test='T4', pose=0, label='unloaded')
    for grams in (500., 1000.):
        s.hold(1.)
        s.hold(force=grams / 1000 * GRAVITY * g_dir, test='T4', pose=0, label='loaded', mass_g=grams)
        s.hold(1.)
        s.hold(test='T4', pose=0, label='unloaded')
    directory = tmp_path_factory.mktemp('friction') / 'run'
    s.write(directory)
    return directory


def test_analysis_recovers_known_truth(recording, capsys):
    friction_analysis.main([str(recording)])
    out = json.loads((recording / 'analysis.json').read_text())
    fit = out['friction']['position']
    assert fit['direction_nm'] == pytest.approx(H_TRUE, abs=.05)
    assert fit['force_comp_n']['p95'] < .2 * fit['force_raw_n']['p95']
    assert fit['cross_validation']['comp']['p95'] < 1.
    unexplained = np.abs([r['unexplained_nm'] for r in out['T1']])
    measured = np.abs([r['ext_diff_nm'] for r in out['T1']])
    assert unexplained.mean() < .25 * measured.mean()
    payload = out['T3']['payload_fit']
    assert payload['com_tcp_m'] == pytest.approx(C_TRUE, abs=.005)
    assert payload['mass_residual_kg'] == pytest.approx(np.linalg.norm(G_TRUE) / GRAVITY, abs=.01)
    for row in out['T4']:
        assert row['measured_n'] == pytest.approx(row['expected_n'], rel=.03)
        assert row['torque_at_a_nm'] < .02
    assert out['T4_direction_spread_deg'] < 1.
    assert out['T2'][0]['label'] == 'x_fast'
    friction_analysis.main(['compare', str(recording), str(recording)])
    assert '用 A 的参数' in capsys.readouterr().out


def test_protocol_steps_and_stillness():
    steps = friction_protocol.protocol(['T0', 'T1', 'T2', 'T3', 'T4'], poses=8, weight_poses=2)
    assert sum(s['test'] == 'T1' for s in steps) == 30 and sum(s['test'] == 'T3' for s in steps) == 16
    assert all('say' in s for s in steps)
    still = [(i, [0.] * 7, [0.] * 7) for i in range(50)]
    assert friction_protocol.stillness(still)['still']
    moved = [(i, [i * .001] + [0.] * 6, [0.] * 7) for i in range(50)]
    assert not friction_protocol.stillness(moved)['still']
    assert not friction_protocol.stillness(still[:3])['still']


def test_position_direction_catches_slow_reversal():
    from attention_insertion.geometry.joint_friction import position_direction_series
    q = np.zeros((300, 7))
    q[:100, 0] = np.linspace(0, .2, 100)        # slow move up (0.2 deg/s at 100 Hz)
    q[100:200, 0] = .2
    q[200:, 0] = np.linspace(.2, .1, 100)       # slow move down
    q[:, 1] = .001 * np.sin(np.arange(300))     # sub-deadband jitter
    s = position_direction_series(q, .03)
    assert s[150, 0] == 1 and s[299, 0] == -1 and (s[:, 1] == 0).all()
    assert (direction_series(np.gradient(q, .01, axis=0), .3)[:, 0] == 0).all()   # velocity rule misses it


def test_rt_frame_unwrap():
    frames = [999_980, 999_990, 0, 10, 20]
    assert friction_analysis.unwrap_frames(frames).tolist() == [999_980, 999_990, 1_000_000, 1_000_010, 1_000_020]


def test_insertion_analysis_with_friction_from_other_recording(recording, tmp_path):
    friction_analysis.main([str(recording)])                     # writes joint_friction.json
    friction_file = recording / 'joint_friction.json'
    assert json.loads(friction_file.read_text())['deadband_deg'] == friction_analysis.DEADBAND_DEG
    arm = CorrectedArm('left', TOOL, marvin_stereo.StereoRobot())
    contact = load_contact_frame(friction_analysis.DEFAULT_CONTACT)
    s = Session(arm, contact)
    z_a = base_pose_of_a(arm.tcp(Q0), contact['T_E_A'])[:3, 2]
    push = np.array([.3, -.4, .5, .2, .1, -.3, .2])
    for k in range(2):
        s.move(Q0 - push, 1.); s.move(Q0, 1.)                    # approach: joints end moving in +push
        s.hold(test='INS', trial=k, label='pre')
        start = s.ns(); s.move(Q0 + .2 * push, 1.)
        s.events.append(dict(test='INS', kind='free', trial=k, label='insert', start_ns=start, end_ns=s.ns()))
        s.hold(force=-5. * z_a, test='INS', trial=k, label='inserted')
        start = s.ns(); s.move(Q0 + push, .5); s.move(Q0, 1.)    # extract: joints end moving in -push
        s.events.append(dict(test='INS', kind='free', trial=k, label='extract', start_ns=start, end_ns=s.ns()))
        s.hold(test='INS', trial=k, label='post')
    ins = tmp_path / 'ins'
    s.write(ins, seed=3)
    friction_analysis.main([str(ins), '--friction', str(friction_file)])
    rows = json.loads((ins / 'analysis.json').read_text())['INS']
    for r in rows:
        assert r['raw']['post']['F'] > 1.                        # direction flip leaves a fake force
        assert r['comp']['post']['F'] < .3                       # removed by the other recording's parameters
        assert r['comp']['inserted']['Fz'] == pytest.approx(-5., abs=.5)
