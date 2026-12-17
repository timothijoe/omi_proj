import cv2
import numpy as np

from attention_insertion.annotation.marker_a import (a_from_marker, caliper_T_A_M, detect, marker_pose,
                                                      nominal_T_A_M)
from attention_insertion.annotation.wrist_a import perturb
from attention_insertion.geometry.se3 import inverse, so3_exp


def render_marker(image, camera, T_C_M, side_m, marker_id, dictionary='DICT_4X4_50', quiet=1 / 3, blur_px=0.):
    """Paint an ArUco marker (with a white quiet zone of `quiet` x side) at T_C_M into image.

    Plane -> pixel is a homography fitted to camera.project over the sticker (fisheye is locally
    projective over ~50 px), rendered 4x supersampled.
    """
    cells = 6
    ppc = 40
    full = cells + 2 * round(quiet * cells)
    tex = np.full((full * ppc, full * ppc), 255, np.uint8)
    # generateImageMarker is OpenCV >= 4.7; scripts/env_ros.sh puts the system 4.6 first (drawMarker)
    draw = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
    m = draw(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), marker_id, cells * ppc)
    o = round(quiet * cells) * ppc
    tex[o:o + cells * ppc, o:o + cells * ppc] = m
    half = side_m / 2 * full / cells
    g = np.linspace(-half, half, 9)
    plane = np.array([[x, y, 0.] for x in g for y in g])
    uv = camera.project((T_C_M[:3, :3] @ plane.T).T + T_C_M[:3, 3])
    # pixel centres are at integer coordinates: a texture edge is at -0.5, and pixel u of the image is
    # at f * (u + 0.5) - 0.5 in the f-times supersampled one
    tex_px = np.c_[(plane[:, 0] + half) / (2 * half) * tex.shape[1], (half - plane[:, 1]) / (2 * half) * tex.shape[0]] - .5
    lo = np.floor(uv.min(0)).astype(int) - 2
    hi = np.ceil(uv.max(0)).astype(int) + 2
    f = 4
    H, _ = cv2.findHomography(tex_px, (uv - lo + .5) * f - .5)
    size = tuple(((hi - lo) * f).tolist())
    warped = cv2.warpPerspective(tex, H, size, flags=cv2.INTER_AREA, borderValue=0).astype(np.float32)
    mask = cv2.warpPerspective(np.full(tex.shape, 255, np.uint8), H, size, flags=cv2.INTER_AREA).astype(np.float32) / 255
    small = (hi - lo)[0], (hi - lo)[1]
    warped = cv2.resize(warped, small, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, small, interpolation=cv2.INTER_AREA)[..., None]
    out = image.astype(np.float32).copy()
    roi = out[lo[1]:hi[1], lo[0]:hi[0]]
    roi[:] = roi * (1 - mask) + warped[..., None] * mask
    if blur_px:
        out = cv2.GaussianBlur(out, (0, 0), blur_px)
    return np.clip(out, 0, 255).astype(np.uint8)


class PinholeCamera:
    K = np.array([[656., 0, 960], [0, 661., 540], [0, 0, 1]])
    D = None

    def __init__(self):
        self.T_F_C = np.eye(4)

    def project(self, p):
        p = np.asarray(p, float).reshape(-1, 3)
        uv = (self.K @ p.T).T
        return uv[:, :2] / uv[:, 2:]


def scene():
    """Camera looks along z_A from 18 cm behind/above, so the grip top face is seen ~55 deg off its normal."""
    T_E_A = np.eye(4)
    T_E_A[:3, :3] = so3_exp([np.radians(-35), 0, 0])
    T_E_A[:3, 3] = [0., .02, .22]
    T_A_M = nominal_T_A_M(0., .3, -64.)
    return PinholeCamera(), T_E_A, T_A_M


def test_marker_pose_recovers_a():
    cam, T_E_A, T_A_M = scene()
    T_C_M = T_E_A @ T_A_M
    side = .012
    img = render_marker(np.full((1080, 1920, 3), 150, np.uint8), cam, T_C_M, side, 3, blur_px=.7)
    found = detect(img)
    assert set(found) == {3}
    side_px = np.linalg.norm(np.roll(found[3], -1, 0) - found[3], axis=1)
    assert side_px.min() < .7 * side_px.max()          # foreshortened like the real view
    errors = []
    for images in (None, [img]):                      # corners only, then refined on the outer edges
        pose = marker_pose(cam, [found[3]], side, images=images)
        assert pose['rms_px'] < .5 and pose['ambiguity'] > 3
        err = inverse(T_E_A) @ a_from_marker(cam, np.eye(4), pose['T_C_M'], T_A_M)
        assert np.degrees(np.arccos(np.clip((np.trace(err[:3, :3]) - 1) / 2, -1, 1))) < 1.5
        errors.append(np.abs(err[:3, 3]).max())
    assert errors[1] < .001                            # A is 64 mm ahead of the marker: rotation error is levered
    assert errors[1] < errors[0]                       # OpenCV corners sit ~0.3 px inside: biased along the view


def test_marker_pose_follows_a_regrasp():
    cam, T_E_A, T_A_M = scene()
    side = .012
    moved = perturb(T_E_A, np.r_[np.radians([12., 0, 0]), [0., .002, -.005]])
    poses = []
    for T in (T_E_A, moved):
        img = render_marker(np.full((1080, 1920, 3), 150, np.uint8), cam, T @ T_A_M, side, 0, blur_px=.7)
        poses.append(a_from_marker(cam, np.eye(4), marker_pose(cam, [detect(img)[0]], side, images=[img])['T_C_M'], T_A_M))
    D = inverse(poses[0]) @ poses[1]
    truth = inverse(T_E_A) @ moved
    assert np.abs(D[:3, 3] - truth[:3, 3]).max() < .001
    assert abs(np.degrees(np.arctan2(D[2, 1], D[1, 1])) - 12.) < 1.


def test_caliper_t_a_m():
    T, info = caliper_T_A_M(12., [3.0, 3.2], [3.2, 3.0], rear_gap_mm=5.)
    assert info['implied_width_mm'] == 18.2
    assert abs(info['x_mm']) < 1e-9
    assert abs(info['z_mm'] - (-75.9 + 5 + 6)) < 1e-9
    assert abs(info['yaw_deg'] - np.degrees(np.arctan2(.2, 12.))) < 1e-3
    assert np.allclose(T[:3, 2], [0, 1, 0])           # normal = y_A
    T2, _ = caliper_T_A_M(12., 3.1, 3.1, front_gap_mm=58.9, quarter_turns=1)
    assert np.allclose(T2[:3, 3], T[:3, 3], atol=1e-9)    # front gap 58.9 = the same spot as rear gap 5
    assert np.allclose(T2[:3, 1], [1, 0, 0], atol=1e-9)   # 'up' of the print turned to +x_A
