"""Payload identification for tool_dyna on synthetic torques with known truth; no robot."""
import json

import numpy as np
import pytest

from attention_insertion.geometry.payload_ident import (GRAVITY, gravity_direction, identify_payload, predicted_residual,
                                                        refine_direction)
from attention_insertion.tools import payload_fit

marvin_stereo = pytest.importorskip('marvin_stereo')
from attention_insertion.geometry.corrected_fk import CorrectedArm  # noqa: E402

Q0 = np.array([89.9, -64.4, -68.7, -86.4, -37.9, -20.1, 11.3])
M0, P0 = 1.3, np.array([0., 0., .070])                 # configured (ruler)
M, P = 2.1, np.array([.015, -.030, .085])             # truth
U = np.array([.3, -.5, -.81]) / np.linalg.norm([.3, -.5, -.81])   # signed gravity direction in BASE
MODULE, MODULE_AT = .08, np.array([0., 0., .25])


@pytest.fixture(scope='module')
def arm():
    return CorrectedArm('left', [0.] * 6, marvin_stereo.StereoRobot())


def snapshot(arm, q, rng, module=True, friction=.1):
    J, R = arm.jacobian(q), arm.flange(q)[:3, :3]
    tau = predicted_residual(J, R, U, M, P, M0, P0, beta=np.r_[.2, -.1, .05, .1, 0., .03, -.02])
    if not module:   # taking the module out removes its weight
        tau = tau - J.T @ np.r_[MODULE * GRAVITY * U, np.cross(R @ MODULE_AT, MODULE * GRAVITY * U)]
    return dict(q_deg=list(q), ext_torque=list(tau + rng.uniform(-friction, friction, 7) + rng.normal(0, .01, 7)))


def poses(arm, rng, n=10, wrist=80.):
    return [snapshot(arm, Q0 + np.r_[rng.uniform(-15, 15, 4), rng.uniform(-wrist, wrist, 3)], rng) for _ in range(n)]


def test_identifies_mass_and_com(arm):
    rng = np.random.default_rng(0)
    pairs = [(snapshot(arm, Q0, rng, friction=0.), snapshot(arm, Q0, rng, module=False, friction=0.))]
    u, module_kg, _ = gravity_direction(pairs, arm)
    assert np.degrees(np.arccos(u @ U)) < 10 and module_kg == pytest.approx(MODULE, abs=.015)   # small module: only roughly
    data = poses(arm, rng)
    u, how = refine_direction(data, arm, u)
    assert how['source'] == 'payload_residual' and np.degrees(np.arccos(u @ U)) < 1.5
    fit = identify_payload(data, arm, u, M0, P0)
    assert fit['mass_kg'] == pytest.approx(M, abs=.06)
    assert np.array(fit['com_flange_m']) == pytest.approx(P, abs=.006)
    assert fit['gravity_span_deg'] > 60


def test_cli_ident_writes_receiver_argument_and_refuses_poor_coverage(arm, tmp_path):
    rng = np.random.default_rng(1)
    tool = dict(tool_kine=[0.] * 6, tool_dyna=[M0, 0., 0., 70., 0., 0., 0., 0., 0., 0.])
    def write(directory, snaps):
        directory.mkdir()
        for i, (snap, kind) in enumerate(snaps):
            (directory / f'pose_{i:03d}.json').write_text(json.dumps(dict(
                snap, schema=payload_fit.POSE_SCHEMA, arm='left', kind=kind, controller_tool=tool, tcp=None)))
    on, off = snapshot(arm, Q0, rng, friction=0.), snapshot(arm, Q0, rng, module=False, friction=0.)
    good = tmp_path / 'good'
    write(good, [(s, 'pose') for s in poses(arm, rng)] + [(on, 'module_on'), (off, 'module_off')])
    payload_fit.main(['ident', str(good)])
    doc = json.loads((good / 'payload_ident.json').read_text())
    assert doc['identified_tool_dyna'][0] == pytest.approx(M, abs=.06) and not doc['problems']
    assert doc['receiver_argument'].startswith("'tool_dynamic_params:=[")
    narrow = tmp_path / 'narrow'
    write(narrow, [(s, 'pose') for s in poses(arm, rng, wrist=5.)] + [(on, 'module_on'), (off, 'module_off')])
    with pytest.raises(SystemExit):
        payload_fit.main(['ident', str(narrow)])
    assert 'orientations too similar' in json.loads((narrow / 'payload_ident.json').read_text())['problems'][0]


def test_sign_comes_from_the_module_even_when_payload_is_lighter(arm):
    global M
    rng = np.random.default_rng(4)
    saved, M = M, .8                                     # truth lighter than configured: residual points "up"
    try:
        pairs = [(snapshot(arm, Q0, rng, friction=0.), snapshot(arm, Q0, rng, module=False, friction=0.))]
        u, _, _ = gravity_direction(pairs, arm)
        data = poses(arm, rng)
        u, how = refine_direction(data, arm, u)
        assert u @ U > .99
        assert identify_payload(data, arm, u, M0, P0)['mass_kg'] == pytest.approx(.8, abs=.06)
    finally:
        M = saved
