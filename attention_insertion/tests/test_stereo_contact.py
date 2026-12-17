"""Stereo-picked points -> T_E_A; synthetic captures, no camera or robot."""
import numpy as np
import pytest

from attention_insertion.annotation.contact_frame import contact_transform
from attention_insertion.annotation.measure_contact_frame import refine_right_u
from attention_insertion.annotation.stereo_contact import head_and_axis, points_in_tcp, summarize
from attention_insertion.geometry.se3 import sdk_xyzabc_to_transform


class FakeArm:
    """Pose table keyed by the first joint value; enough to test the frame chain."""
    def __init__(self, poses):
        self.poses = poses

    def tcp(self, q_deg):
        return self.poses[int(q_deg[0])]


def synthetic(head_e, tail_e, n=4, noise_m=0., seed=0):
    rng = np.random.default_rng(seed)
    poses = {i: sdk_xyzabc_to_transform(np.r_[rng.uniform(-300, 300, 3), rng.uniform(-150, 150, 3)])
             for i in range(n)}
    captures = []
    for i, T in poses.items():
        to_b = lambda p: (T @ np.r_[p, 1.])[:3] + rng.normal(0, noise_m, 3)
        captures.append(dict(q_deg=[i] + [0] * 6, points=dict(head=to_b(head_e), tail=to_b(tail_e))))
    return captures, FakeArm(poses)


def test_points_return_to_tcp_frame_and_give_axis():
    head, tail = np.array([.021, .001, -.002]), np.array([-.019, .002, -.001])
    captures, arm = synthetic(head, tail)
    points = points_in_tcp(captures, arm)
    assert points['head'] == pytest.approx(np.tile(head, (4, 1)))
    origin_mm, axis = head_and_axis(points)
    assert origin_mm == pytest.approx(head * 1000)
    assert axis == pytest.approx((head - tail) / np.linalg.norm(head - tail))
    T = contact_transform(origin_mm, axis, measured_in='tcp')
    assert T[:3, 3] == pytest.approx(head) and T[:3, 2] == pytest.approx(axis)
    assert summarize(points)['head']['max_dev_mm'] == pytest.approx(0., abs=1e-9)


def test_spread_reports_inconsistent_captures():
    captures, arm = synthetic(np.array([.02, 0, 0]), np.array([-.02, 0, 0]), n=6, noise_m=.001)
    stats = summarize(points_in_tcp(captures, arm))
    assert .3 < stats['head']['max_dev_mm'] < 5. and stats['head']['count'] == 6


def test_head_tail_too_close_and_missing_head():
    captures, arm = synthetic(np.array([.02, 0, 0]), np.array([.018, 0, 0]))
    with pytest.raises(ValueError, match='apart'):
        head_and_axis(points_in_tcp(captures, arm))
    with pytest.raises(ValueError, match='head'):
        head_and_axis({'tail': np.zeros((1, 3))})


def test_right_u_refined_along_row():
    rng = np.random.default_rng(3)
    left = (rng.random((200, 300)) * 255).astype(np.uint8)
    disparity = 37
    right = np.roll(left, -disparity, axis=1)
    u, score = refine_right_u(left, right, 150., 100., 150 - disparity + 5.)
    assert score > .99 and u == pytest.approx(150 - disparity, abs=.05)
    assert refine_right_u(left, right, 3., 100., 50.)[0] is None


def test_fit_model_points_recovers_pose_and_residuals():
    # no scipy here: under scripts/env_ros.sh the system numpy 1.26 comes first and the venv scipy fails to import
    from attention_insertion.annotation.stereo_contact import fit_model_points
    from attention_insertion.geometry.module import load_module
    from attention_insertion.geometry.se3 import so3_exp
    model = load_module()['keypoints']
    T = np.eye(4)
    T[:3, :3] = so3_exp([0, 0, np.radians(25)]) @ so3_exp([0, np.radians(-80), 0]) @ so3_exp([np.radians(10), 0, 0])
    T[:3, 3] = [.058, -.003, .009]
    rng = np.random.default_rng(0)
    points_e = {n: (T[:3, :3] @ p + T[:3, 3] + rng.normal(0, .0003, 3))[None] for n, p in model.items()}
    points_e['head'] = np.zeros((1, 3))                      # unrelated names are ignored
    fit, residual = fit_model_points(points_e, model)
    assert np.allclose(fit[:3, 3], T[:3, 3], atol=.0006)
    assert np.degrees(np.arccos((np.trace(fit[:3, :3].T @ T[:3, :3]) - 1) / 2)) < 1.
    assert set(residual) == set(model) and max(residual.values()) < 1.5


def test_fit_model_points_needs_three_non_collinear():
    from attention_insertion.annotation.stereo_contact import fit_model_points
    model = {'a': np.zeros(3), 'b': np.array([.01, 0, 0]), 'c': np.array([.02, 0, 0])}
    pts = {k: v[None] for k, v in model.items()}
    assert fit_model_points({'a': pts['a'], 'b': pts['b']}, model) is None
    with pytest.raises(ValueError):
        fit_model_points(pts, model)
