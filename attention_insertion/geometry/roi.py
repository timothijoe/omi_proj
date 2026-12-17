"""Where the region around A falls in each camera image.

The region is a box in the A frame (z = insertion direction): half_width sideways, `back`
behind A (the module) and `front` ahead of A (where the socket will be). Its corners are
projected through the camera chain; the pixel box is their bounding rectangle clipped to
the image.
"""
import numpy as np

from .cameras import head_stereo_project

HEAD_IMAGE_SIZE = (1280, 960)     # rectified, per eye


def region_corners_a(half_width_m=.015, back_m=.02, front_m=.04):
    """(8, 3) corners of the region box in the A frame."""
    return np.array([[x, y, z] for x in (-half_width_m, half_width_m) for y in (-half_width_m, half_width_m)
                     for z in (-back_m, front_m)])


def box_edges(corners, samples=12):
    """Points along the 12 edges (fisheye images bend straight edges, so sample them)."""
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count('1') == 1]
    t = np.linspace(0, 1, samples)[:, None]
    return [corners[i] + t * (corners[j] - corners[i]) for i, j in edges]


def _box(uv, size):
    ok = np.isfinite(uv).all(1)
    if not ok.any():
        return None, 0.
    inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    lo = np.clip(uv[ok].min(0), 0, np.array(size) - 1)
    hi = np.clip(uv[ok].max(0), 0, np.array(size) - 1)
    return [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])], float(inside.mean())


def roi_in_cameras(T_B_A, q_deg, wrist=None, stereo=None, corners_a=None):
    """{camera: {a_px, box_px [u0, v0, u1, v1], corners_inside, image_size}} for each given camera."""
    corners_a = region_corners_a() if corners_a is None else np.asarray(corners_a, float)
    to_b = lambda p: (np.asarray(T_B_A)[:3, :3] @ np.asarray(p, float).T).T + np.asarray(T_B_A)[:3, 3]
    a_b, corners_b = to_b([[0., 0., 0.]]), to_b(corners_a)
    out = {}
    if wrist is not None:
        a_px = wrist.project_base_points(a_b, q_deg)[0]
        box, inside = _box(wrist.project_base_points(corners_b, q_deg), wrist.image_size)
        out['wrist_raw'] = dict(a_px=a_px.tolist(), box_px=box, corners_inside=inside, image_size=list(wrist.image_size))
    if stereo is not None:
        a_px, uv = head_stereo_project(stereo, a_b)[0], head_stereo_project(stereo, corners_b)
        for k, eye in enumerate(('head_left_rect', 'head_right_rect')):
            box, inside = _box(uv[:, 2 * k:2 * k + 2], HEAD_IMAGE_SIZE)
            out[eye] = dict(a_px=a_px[2 * k:2 * k + 2].tolist(), box_px=box, corners_inside=inside,
                            image_size=list(HEAD_IMAGE_SIZE))
    return out
