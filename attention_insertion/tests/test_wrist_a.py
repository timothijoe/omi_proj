import numpy as np
import pytest

from attention_insertion.annotation.wrist_a import WRIST_POINTS, perturb, solve
from attention_insertion.geometry.module import load_module
from attention_insertion.geometry.se3 import inverse


class PinholeCamera:
    """Stand-in for WristCamera: ideal pinhole, camera 20 cm behind the module looking along z_A."""
    K = np.array([[656., 0, 960], [0, 661., 540], [0, 0, 1]])

    def __init__(self):
        self.T_F_C = np.eye(4)

    def project(self, p):
        p = np.asarray(p, float).reshape(-1, 3)
        uv = (self.K @ p.T).T
        return uv[:, :2] / uv[:, 2:]


def setup():
    module = load_module()
    T_E_A = np.eye(4)
    T_E_A[:3, 3] = [0., .05, .23]
    return module, PinholeCamera(), np.eye(4), T_E_A


def clicks(module, cam, T_F_E, T_E_A, names):
    T = inverse(cam.T_F_C) @ T_F_E @ T_E_A
    return {n: cam.project([T[:3, :3] @ module['keypoints'][n] + T[:3, 3]])[0] for n in names}


def test_recovers_pose_from_exact_clicks():
    module, cam, T_F_E, truth = setup()
    prior = perturb(truth, np.r_[np.radians([1., -2., 1.5]), [.003, -.002, .004]])
    names = ('front_top_left', 'front_top_right', 'step_top_left', 'step_top_right')
    r = solve(clicks(module, cam, T_F_E, truth, names), module, cam, T_F_E, prior,
              prior_sigma_mm=1e3, prior_sigma_deg=1e3)
    assert np.abs(r['T_E_A'][:3, 3] - truth[:3, 3]).max() < 1e-5
    assert max(r['residual_px'].values()) < 1e-3
    assert r['sigma_a']['z_mm'] > r['sigma_a']['x_mm']   # looking along z_A: depth is the weak axis


def test_needs_three_points():
    module, cam, T_F_E, truth = setup()
    with pytest.raises(ValueError):
        solve(clicks(module, cam, T_F_E, truth, WRIST_POINTS[:2]), module, cam, T_F_E, truth)


def test_edge_clicks_anywhere_on_the_edge():
    module, cam, T_F_E, truth = setup()
    T = inverse(cam.T_F_C) @ T_F_E @ truth
    px = clicks(module, cam, T_F_E, truth, ('front_top_left', 'front_top_right'))
    for name, (a, b) in module['edges'].items():
        for k, f in ((1, .2), (2, .55)):          # arbitrary spots, not the hint positions
            px[f'{name}_{k}'] = cam.project([T[:3, :3] @ (a + f * (b - a)) + T[:3, 3]])[0]
    prior = perturb(truth, np.r_[np.radians([1., -1., .5]), [.002, -.002, .003]])
    r = solve(px, module, cam, T_F_E, prior, prior_sigma_mm=1e3, prior_sigma_deg=1e3)
    assert max(r['residual_px'].values()) < .05
    assert np.abs(r['T_E_A'][:3, 3] - truth[:3, 3]).max() < 2e-4


def render(module, cam, T_F_E, T_E_A, size=(1080, 1920)):
    """Synthetic wrist view: grey top face of the front segment on a dark background, black rear part."""
    import cv2
    img = np.full(size + (3,), 60, np.uint8)
    T = inverse(cam.T_F_C) @ T_F_E @ T_E_A
    px = lambda pts: np.round(cam.project([T[:3, :3] @ np.asarray(p) + T[:3, 3] for p in pts]) * 16).astype(np.int32)
    kp = module['keypoints']
    rear = [kp['silver_end_left'], kp['silver_end_right'], [-.0091, .00785, -.0759], [.0091, .00785, -.0759]]
    top = [kp['front_top_left'], kp['front_top_right'], kp['silver_end_right'], kp['silver_end_left']]
    cv2.fillPoly(img, [px(rear)], (15, 15, 15), cv2.LINE_AA, shift=4)
    cv2.fillPoly(img, [px(top)], (190, 190, 190), cv2.LINE_AA, shift=4)
    return cv2.GaussianBlur(img, (0, 0), 1.)


def test_auto_follows_a_regrasp():
    from attention_insertion.annotation.wrist_a_auto import EdgeFit, relative_fit
    module, cam, T_F_E, T_ref = setup()
    T_ref = T_ref.copy()
    T_ref[:3, :3] = so3_x(np.radians(-12))           # looking down at the module like the real wrist camera
    moved = perturb(T_ref, np.r_[np.radians(1.5), 0, 0, 0, .002, -.003])   # pitch, up, in: what a regrasp changes
    fit = EdgeFit(module, cam, T_F_E)
    ref_img = render(module, cam, T_F_E, T_ref)
    r = relative_fit(fit, ref_img, render(module, cam, T_F_E, moved), T_ref, fit.signs(ref_img, T_ref))
    D = inverse(moved) @ r['T_E_A']
    assert np.abs(D[:2, 3]).max() < 5e-4      # across the view: well observed
    assert abs(D[2, 3]) < 5e-3                # in/out is along the view (apparent size only, ~5 mm/px)
    assert np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))) < 1.  # synthetic: 0.53 deg (pitch couples with in/out)


def so3_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
