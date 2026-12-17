"""Per-grasp A from an ArUco marker on the module's grip-segment top face (wrist camera, no clicks).

The marker is rigid on the module, so T_A_M (marker in A) is fixed once per sticker; each grasp
then needs only the marker pose in the wrist camera:

  T_E_A = inv(T_C_E) @ T_C_M @ inv(T_A_M),   T_C_E = inv(T_F_C) @ T_F_E   (flange-rigid, no joints)

Replaces the edge alignment (wrist_a_auto.py) whose 'up' and 'in/out' were nearly interchangeable
along the line of sight and which picked the socket lip as the module front (2026-11-05).
The wrist sees the grip top face ~60 deg from its normal at ~18 cm: a 12 mm marker is ~45 x 22 px.
Simulated corner noise 0.3 px -> A within ~0.5 / 0.7 / 1.2 mm (x / y / z_A) per frame; frames
are averaged by solving one pose over all their corners.

Marker frame M (OpenCV IPPE_SQUARE): corners TL, TR, BR, BL at (-s/2, s/2), (s/2, s/2),
(s/2, -s/2), (-s/2, -s/2); x right, y up on the printed marker, z out of the face.

  calibrate  T_A_M from caliper gaps (marker edges to the module's side faces and front edge / rear
             face) or from a clicked A (wrist_a.py) on the same image; writes the marker file
  measure    marker -> contact_frame.json (+ wrist_check.png)
  detect     only report what the detector sees (ids, size in px, corner sharpness)

  python -m attention_insertion.annotation.marker_a detect [--source ...]
  python -m attention_insertion.annotation.marker_a calibrate MARKER.json --id 0 --side-mm 12.0 \
      --left-gap-mm 3.1 --right-gap-mm 3.1 --rear-gap-mm 5.0
  python -m attention_insertion.annotation.marker_a measure local/grasps/marker_<time> --marker MARKER.json
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

from ..geometry.cameras import WRIST_DIR, UndistortedWristCamera, load_wrist_camera
from ..geometry.module import DEFAULT_MODULE, load_module
from ..geometry.se3 import inverse, so3_exp, so3_log
from .contact_frame import DEFAULT_TOOL_XYZABC, contact_document, describe, write_document
from .wrist_a import levenberg_marquardt, module_center_px, overlay, overlay_zoom, perturb

MARKER_SCHEMA = 'attention-module-marker-v1'
DEFAULT_MARKER = 'local/insertion_v2/markers/module_marker.json'
REFERENCE = 'local/grasps/ep_20261105_151806/contact_frame.json'   # clicked A; picks the sticker's 90-deg orientation
DICTIONARY = 'DICT_4X4_50'
GRIP_TOP_MM, HALF_WIDTH_MM, REAR_MM = 7.85, 9.1, -75.9    # module_spts_qsfp28.json (grip segment)
THICKNESS_MM = .1
FRAMES = 10
CORNER_SIGMA_PX = .3
MAX_RMS_PX, MIN_FRAME_FRACTION = 1., .5
AMBIGUITY_RATIO = 3.          # second planar solution must fit this much worse (rms) to be ruled out
CLAMP_WARN_MM, CLAMP_WARN_DEG = 2., 3.   # x_A, roll, yaw should not change between grasps (fingers clamp the sides)
MAX_NORMAL_DEG = 40.          # chosen marker normal vs the prior grasp's y_A (pitch up to ~25 deg seen)
MAX_CHANGE_DEG = 35.          # beyond: a misread marker (corners rotated by 90 deg), not a regrasp (~25 deg seen)


def marker_object_points(side_m):
    s = side_m / 2
    return np.array([[-s, s, 0.], [s, s, 0.], [s, -s, 0.], [-s, -s, 0.]])


def detector(dictionary=DICTIONARY):
    """detectMarkers(gray) -> (corners, ids). scripts/env_ros.sh puts the system OpenCV 4.6 first, whose
    aruco has no ArucoDetector (DetectorParameters() there segfaults), so both APIs are handled."""
    import cv2
    aruco = cv2.aruco
    new_api = hasattr(aruco, 'ArucoDetector')
    params = aruco.DetectorParameters() if new_api else aruco.DetectorParameters_create()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3          # cells are only ~4 px along the foreshortened direction
    params.minMarkerPerimeterRate = .01         # ~130 px perimeter on a 1920 px image
    d = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
    if new_api:
        return aruco.ArucoDetector(d, params).detectMarkers
    return lambda gray: aruco.detectMarkers(gray, d, parameters=params)[:2]


UPSCALES = (2, 4, 3)
SEARCH_ROI = (600, 500, 1300, 1000)    # u0, v0, u1, v1 px where the grasped module is seen (raw; the undistorted
                                       # 110 deg image has nearly the same scale near the centre)


def detect(image, dictionary=DICTIONARY, roi=SEARCH_ROI):
    """{id: (4, 2) raw-pixel corners TL, TR, BR, BL}.

    Real marker at Home (2026-11-06): ~38 x 16 px, ~2.5 px per cell along the insertion direction,
    not found at full resolution; found on a 2x / 4x cubic upscale of the module region.
    """
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    detect_fn = detector(dictionary)
    found = {}
    corners, ids = detect_fn(gray)[:2]
    if ids is not None:
        found = {int(i): np.asarray(c).reshape(4, 2).astype(float) for i, c in zip(np.ravel(ids), corners)}
    u0, v0, u1, v1 = roi
    crop = gray[v0:v1, u0:u1]
    for f in UPSCALES:
        if found:
            break
        big = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        corners, ids = detect_fn(big)[:2]
        if ids is not None:
            # pixel centres at integers: upscaled U <-> raw u = (U + 0.5) / f - 0.5
            found = {int(i): (np.asarray(c).reshape(4, 2) + .5) / f - .5 + [u0, v0] for i, c in zip(np.ravel(ids), corners)}
    return found


def normalized(camera, uv):
    """Undistorted normalised image coordinates (n, 2): fisheye if the camera has D, else pinhole K."""
    import cv2
    uv = np.asarray(uv, float).reshape(-1, 1, 2)
    D = getattr(camera, 'D', None)
    if D is not None:
        return cv2.fisheye.undistortPoints(uv, camera.K, D).reshape(-1, 2)
    h = np.c_[uv.reshape(-1, 2), np.ones(len(uv))] @ np.linalg.inv(camera.K).T
    return h[:, :2] / h[:, 2:]


def to_transform(rvec, tvec):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = so3_exp(np.ravel(rvec)), np.ravel(tvec)
    return T


def marker_pose(camera, frames, side_m, sigma_px=CORNER_SIGMA_PX, images=None, prior_normal=None):
    """T_C_M from one or more (4, 2) corner sets of the same (static) marker.

    Both planar-PnP solutions (IPPE) of the first frame are refined on all frames through the real
    (fisheye) projection; the better one wins. At this oblique view the second one is usually far
    worse; 'ambiguity' = rms ratio second / best (small = do not trust the result).
    With the frames' images the result is then refined on the marker's outer edges (refine_on_edges);
    rms_px is then the edge rms and corner_rms_px the corners' (biased ~0.3 px inwards).
    prior_normal: expected marker normal in the camera (y_A of a previous grasp). The real 10 mm
    marker (38 x 16 px, 2026-11-06) gave two solutions within 1.2x rms and the wrong one won;
    among the solutions fitting within AMBIGUITY_RATIO of the best, the one whose normal is
    nearest the prior is taken ('normal_vs_prior_deg'); both are refined on the edges first.
    """
    import cv2
    obj = marker_object_points(side_m)
    uv = np.array(frames, float).reshape(-1, 4, 2)
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, normalized(camera, uv[0]).reshape(-1, 1, 2), np.eye(3), None,
                                            flags=cv2.SOLVEPNP_IPPE_SQUARE)
    scale = np.r_[[.05] * 3, [.002] * 3]
    results = []
    for rv, tv in zip(rvecs[:n], tvecs[:n]):
        T0 = to_transform(rv, tv)

        def residual(d, T0=T0):
            T = perturb(T0, d)
            p = camera.project((T[:3, :3] @ obj.T).T + T[:3, 3])
            return np.nan_to_num((p[None] - uv).ravel() / sigma_px, nan=1e3)

        x, J = levenberg_marquardt(residual, scale)
        r = residual(x) * sigma_px
        results.append(dict(T_C_M=perturb(T0, x), rms_px=float(np.sqrt(np.mean(r ** 2))), J=J))
    results.sort(key=lambda r: r['rms_px'])
    ambiguity = float(results[1]['rms_px'] / max(results[0]['rms_px'], 1e-3)) if len(results) > 1 else np.inf
    for r in results:
        r['corner_rms_px'] = r['rms_px']
        if images is not None:
            T, rms, J, n = refine_on_edges(camera, images, r['T_C_M'], side_m, sigma_px=sigma_px)
            r.update(edge_shift_mm=round(float(np.linalg.norm(T[:3, 3] - r['T_C_M'][:3, 3]) * 1000), 3),
                     T_C_M=T, rms_px=rms, J=J, edge_points=n)
        r['normal_deg'] = (float(np.degrees(np.arccos(np.clip(r['T_C_M'][:3, 2] @ prior_normal, -1, 1))))
                           if prior_normal is not None else None)
    if prior_normal is not None:
        # 2026-11-06 repeat runs: the wrong solution fitted the corners 3-5x better and the edges as
        # well (0.3 px), so the fit cannot choose; any solution fitting within MAX_RMS_PX is
        # plausible and the prior decides
        results.sort(key=lambda r: (r['rms_px'] > MAX_RMS_PX, r['normal_deg']))
    best = results[0]
    cov = np.linalg.inv(best['J'].T @ best['J'])
    obj_c = lambda T: (T[:3, :3] @ obj.T).T + T[:3, 3]
    per_frame = [float(np.sqrt(np.mean((camera.project(obj_c(best['T_C_M'])) - f) ** 2))) for f in uv]
    out = dict(T_C_M=best['T_C_M'], rms_px=best['rms_px'], cov=cov, per_frame_rms_px=per_frame,
               ambiguity=ambiguity, frames=len(uv), corner_rms_px=best['corner_rms_px'],
               normal_vs_prior_deg=best['normal_deg'], other_normal_vs_prior_deg=[r['normal_deg'] for r in results[1:]],
               other_rms_px=[round(r['rms_px'], 3) for r in results[1:]],
               edge_shift_mm=best.get('edge_shift_mm'), edge_points=best.get('edge_points'))
    return out


EDGE_TRIM, EDGE_SAMPLES, EDGE_IN_PX, EDGE_OUT_PX = .15, 12, 1.5, 2.5


def edge_points(gray, camera, T_C_M, side_m):
    """Sub-pixel outer edges of the black square near its projection at T_C_M.

    OpenCV's corner refinement sits ~0.3 px inside the true corners on this small, foreshortened
    marker (synthetic check), i.e. ~2 mm too far along the line of sight. Edges are unbiased: on
    each side (ends trimmed) take the strongest dark->light gradient going outwards, parabolic
    peak. The search reaches only EDGE_IN_PX inwards: the first bit edge is one cell (~4 px) in.
    Returns (marker-plane points (n, 3), image points (n, 2), outward image normals (n, 2)).
    """
    import cv2
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    obj = marker_object_points(side_m)
    to_c = lambda p: (T_C_M[:3, :3] @ p.T).T + T_C_M[:3, 3]
    f = EDGE_TRIM + (1 - 2 * EDGE_TRIM) * (np.arange(EDGE_SAMPLES) + .5) / EDGE_SAMPLES
    P = np.concatenate([obj[k] + f[:, None] * (obj[(k + 1) % 4] - obj[k]) for k in range(4)])
    outward = np.repeat(np.array([[0, 1, 0], [1, 0, 0], [0, -1, 0], [-1, 0, 0]], float), EDGE_SAMPLES, 0)
    uv = camera.project(to_c(P))
    nrm = camera.project(to_c(P + 2e-4 * outward)) - uv
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    steps = np.arange(-EDGE_IN_PX, EDGE_OUT_PX + 1e-9, .25)
    pts = (uv[:, None, :] + steps[None, :, None] * nrm[:, None, :]).reshape(-1, 2).astype(np.float32)
    sample = lambda img: cv2.remap(img, pts[:, 0].reshape(1, -1), pts[:, 1].reshape(1, -1), cv2.INTER_LINEAR).reshape(len(uv), -1)
    g = sample(gx) * nrm[:, :1] + sample(gy) * nrm[:, 1:]
    k = np.clip(np.argmax(g, axis=1), 1, len(steps) - 2)
    i = np.arange(len(uv))
    a, b, c = g[i, k - 1], g[i, k], g[i, k + 1]
    sub = np.clip(.5 * (a - c) / np.where(np.abs(a - 2 * b + c) > 1e-6, a - 2 * b + c, -1e-6), -.5, .5)
    off = steps[k] + sub * (steps[1] - steps[0])
    strong = b > .5 * np.median(g.max(1))
    return P[strong], (uv + off[:, None] * nrm)[strong], nrm[strong]


def refine_on_edges(camera, images, T_C_M, side_m, iterations=3, sigma_px=CORNER_SIGMA_PX):
    """T_C_M re-solved on the outer-edge points of all frames (point-to-edge normal distance)."""
    import cv2
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) if im.ndim == 3 else im.astype(np.float32)
             for im in images]
    scale = np.r_[[.05] * 3, [.002] * 3]
    for _ in range(iterations):
        data = [edge_points(g, camera, T_C_M, side_m) for g in grays]
        P = np.concatenate([d[0] for d in data])
        target = np.concatenate([d[1] for d in data])
        nrm = np.concatenate([d[2] for d in data])

        def residual(d, T0=T_C_M):
            T = perturb(T0, d)
            p = camera.project((T[:3, :3] @ P.T).T + T[:3, 3])
            return np.nan_to_num(np.einsum('ij,ij->i', p - target, nrm) / sigma_px, nan=1e3)

        x, J = levenberg_marquardt(residual, scale)
        T_C_M = perturb(T_C_M, x)
    r = residual(np.zeros(6), T_C_M) * sigma_px
    return T_C_M, float(np.sqrt(np.mean(r ** 2))), J, len(P)


def grasp_constrained(camera, images, T_F_E, T_ref, T_A_M, side_m, T_start, iterations=3, sigma_px=CORNER_SIGMA_PX):
    """T_E_A = T_ref @ exp(pitch about x_A, shift (0, y, z) in A): the fingers clamp the side faces, so
    x_A, yaw and roll stay as in the calibration grasp. Solved on the marker's outer edges.

    2026-11-06, same grasp, 5 runs of the free 6-DOF fit: two clusters (roll +0.8 deg / y 1.3 mm and
    roll -7 deg / y 5 mm): a 38 x 16 px marker seen 60 deg off its normal hardly fixes its sideways
    tilt. The clamp removes that freedom. Returns (T_E_A, edge rms px, (3, 3) covariance, pitch deg, shift mm).
    """
    import cv2
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in images]
    T_C_E = inverse(camera.T_F_C) @ T_F_E
    full = lambda d: np.r_[d[0], 0., 0., 0., d[1], d[2]]
    D0 = inverse(T_ref) @ T_start                     # start: the 6-DOF result projected on the clamp model
    x = np.array([so3_log(D0[:3, :3])[0], D0[1, 3], D0[2, 3]])
    scale = np.array([.05, .002, .002])
    for _ in range(iterations):
        T_C_M = T_C_E @ perturb(T_ref, full(x)) @ T_A_M
        data = [edge_points(g, camera, T_C_M, side_m) for g in grays]
        P, target, nrm = (np.concatenate([d[k] for d in data]) for k in range(3))

        def residual(d, x0=x):
            T = T_C_E @ perturb(T_ref, full(x0 + d)) @ T_A_M
            uv = camera.project((T[:3, :3] @ P.T).T + T[:3, 3])
            return np.nan_to_num(np.einsum('ij,ij->i', uv - target, nrm) / sigma_px, nan=1e3)

        dx, J = levenberg_marquardt(residual, scale)
        x = x + dx
    r = residual(np.zeros(3)) * sigma_px
    return (perturb(T_ref, full(x)), float(np.sqrt(np.mean(r ** 2))), np.linalg.inv(J.T @ J),
            float(np.degrees(x[0])), (x[1:] * 1000).round(2).tolist())


SIDE_Z_MM = ((-6., -50.), (-55., -68.))     # front-segment and grip top side edges used for the lateral fit
SIDE_WINDOWS_PX = (8, 5, 3, 3)


def side_samples(module, step_mm=1.):
    """Points on the module's top side edges (A frame, m): front segment at its top height, grip at its."""
    top = {name: hi[1] for name, (lo, hi) in module['segments'].items()}
    half = max(hi[0] for lo, hi in module['segments'].values())
    pts = []
    for (z0, z1), y in zip(SIDE_Z_MM, (top['front'], top['grip'])):
        for z in np.arange(z0, z1 - 1e-9, -step_mm) / 1000:
            pts += [[half, y, z], [-half, y, z]]
    return np.array(pts)


def lateral_fit(camera, images, T_F_E, T_E_A, module):
    """x_A shift and yaw (about y_A, through A) that put the module's top side edges on the strongest
    image edges; pitch / y / z stay (the marker fixes them). The near-axial wrist view sees the
    sides well; 2026-11-06 the caliper T_A_M left the outline ~5 px right at the front.
    Returns (T_E_A refined, x mm, yaw deg, rms px, inlier fraction)."""
    import cv2
    grays = [cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.) for im in images]
    grads = [(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) for g in grays]
    P = side_samples(module)
    T_C_E = inverse(camera.T_F_C) @ T_F_E
    full = lambda d: np.r_[0., d[1], 0., d[0], 0., 0.]
    x = np.zeros(2)

    def project(d):
        T = T_C_E @ perturb(T_E_A, full(d))
        to_c = lambda q: (T[:3, :3] @ q.T).T + T[:3, 3]
        uv = camera.project(to_c(P))
        t = camera.project(to_c(P + [0, 0, .0005])) - uv
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        return uv, np.c_[-t[:, 1], t[:, 0]]

    for window in SIDE_WINDOWS_PX:
        uv, nrm = project(x)
        steps = np.arange(-window, window + 1e-9, .25)
        pts = (uv[:, None, :] + steps[None, :, None] * nrm[:, None, :]).reshape(-1, 2).astype(np.float32)
        g = 0
        for gx, gy in grads:
            sample = lambda img: cv2.remap(img, pts[:, 0].reshape(1, -1), pts[:, 1].reshape(1, -1),
                                           cv2.INTER_LINEAR).reshape(len(uv), -1)
            g = g + np.abs(sample(gx) * nrm[:, :1] + sample(gy) * nrm[:, 1:])
        k = np.argmax(g, axis=1)
        strong = (g[np.arange(len(uv)), k] > .5 * np.median(g.max(1))) & (np.abs(steps[k]) < window - .25)
        target = uv + steps[k][:, None] * nrm

        def residual(d, x0=x, strong=strong, target=target, nrm=nrm, window=window):
            p, _ = project(x0 + d)
            r = np.einsum('ij,ij->i', p[strong] - target[strong], nrm[strong])
            return np.clip(r, -window, window)

        dx, _ = levenberg_marquardt(residual, np.array([.001, .01]))
        x = x + dx
    r = residual(np.zeros(2))
    inlier = np.abs(r) < 1.5
    return (perturb(T_E_A, full(x)), float(x[0] * 1000), float(np.degrees(x[1])),
            float(np.sqrt(np.mean(r[inlier] ** 2))) if inlier.any() else np.inf, float(inlier.mean()))


def a_sigma(T_C_M, cov, T_A_M):
    """1-sigma of A (x/y/z mm, rx/ry/rz deg in A) from the marker-pose covariance (perturbation in M)."""
    J = np.zeros((6, 6))
    T_M_A = inverse(T_A_M)
    for k in range(6):
        d = np.zeros(6)
        d[k] = 1e-6
        D = inverse(T_M_A) @ perturb(np.eye(4), d) @ T_M_A        # same perturbation seen in A
        J[:3, k], J[3:, k] = so3_log(D[:3, :3]) / 1e-6, D[:3, 3] / 1e-6
    s = np.sqrt(np.diag(J @ cov @ J.T))
    return dict(zip(('rx_deg', 'ry_deg', 'rz_deg'), np.degrees(s[:3]).round(3).tolist())) \
        | dict(zip(('x_mm', 'y_mm', 'z_mm'), (s[3:] * 1000).round(3).tolist()))


def nominal_T_A_M(theta_deg, x_mm, z_mm, thickness_mm=THICKNESS_MM):
    """Marker flat on the grip top face (z_M = y_A), centre (x, top + thickness, z) in A, rotated
    theta about y_A: y_M (the printed marker's 'up') = R_y(theta) z_A (theta = 0: up points to the front)."""
    t = np.radians(theta_deg)
    y_M = np.array([np.sin(t), 0., np.cos(t)])
    z_M = np.array([0., 1., 0.])
    T = np.eye(4)
    T[:3, :3] = np.c_[np.cross(y_M, z_M), y_M, z_M]
    T[:3, 3] = np.array([x_mm, GRIP_TOP_MM + thickness_mm, z_mm]) / 1000
    return T


def caliper_T_A_M(side_mm, left_gap_mm, right_gap_mm, front_gap_mm=None, rear_gap_mm=None, quarter_turns=0,
                  thickness_mm=THICKNESS_MM):
    """T_A_M from caliper gaps to the marker's black edges.

    left/right gap: from the module's left (+x_A, as seen from behind toward the socket) / right side
    face to the nearest marker edge; one value, or two (at the marker's front end, at its rear end)
    to also get the sticker's small rotation. front gap: module front edge (A, z = 0) to the marker's
    front edge; rear gap: rear face (z = -75.9) to the marker's rear edge.
    """
    left, right = np.atleast_1d(left_gap_mm).astype(float), np.atleast_1d(right_gap_mm).astype(float)
    x = (right.mean() - left.mean()) / 2
    angles = []
    if len(left) == 2:
        angles.append(np.degrees(np.arctan2(left[1] - left[0], side_mm)))     # left edge rear -> front: dx = g_r - g_f
    if len(right) == 2:
        angles.append(np.degrees(np.arctan2(right[0] - right[1], side_mm)))
    yaw = float(np.mean(angles)) if angles else 0.
    if (front_gap_mm is None) == (rear_gap_mm is None):
        raise ValueError('give exactly one of front_gap_mm / rear_gap_mm')
    z = -(front_gap_mm + side_mm / 2) if front_gap_mm is not None else REAR_MM + rear_gap_mm + side_mm / 2
    width = left.mean() + right.mean() + side_mm
    return nominal_T_A_M(90. * quarter_turns + yaw, x, z, thickness_mm), dict(
        x_mm=round(x, 3), z_mm=round(z, 3), yaw_deg=round(yaw, 3), implied_width_mm=round(width, 3))


def a_from_marker(camera, T_F_E, T_C_M, T_A_M):
    return inverse(inverse(camera.T_F_C) @ T_F_E) @ T_C_M @ inverse(T_A_M)


def rotation_deg(R):
    return float(np.degrees(np.linalg.norm(so3_log(R))))


def change(T_ref, T):
    """T in T_ref's A frame: translation (mm) of A and rotation vector (deg; x = pitch, y = yaw, z = roll)."""
    D = inverse(T_ref) @ T
    return dict(translation_a_mm=(D[:3, 3] * 1000).round(2).tolist(),
                rotvec_a_deg=np.degrees(so3_log(D[:3, :3])).round(2).tolist(), rot_deg=round(rotation_deg(D[:3, :3]), 2))


def describe_T_A_M(T_A_M):
    """How T_A_M compares to 'flat on the grip top face'."""
    z_M = T_A_M[:3, 2]
    y_M = T_A_M[:3, 1]
    return dict(center_a_mm=(T_A_M[:3, 3] * 1000).round(2).tolist(),
                normal_vs_y_a_deg=round(float(np.degrees(np.arccos(np.clip(z_M @ [0, 1, 0], -1, 1)))), 2),
                height_above_grip_top_mm=round(float(T_A_M[1, 3] * 1000 - GRIP_TOP_MM), 2),
                up_angle_about_y_a_deg=round(float(np.degrees(np.arctan2(y_M[0], y_M[2]))), 2))


def load_marker(path):
    data = json.loads(Path(path).read_text())
    if data.get('schema') != MARKER_SCHEMA:
        raise ValueError(f'{path}: not a module marker file')
    return dict(data, T_A_M=np.array(data['T_A_M'], float))


def grab_images(source, count):
    """count raw wrist frames from the camera or from a CompressedImage topic."""
    import cv2
    if source != 'camera':
        import time
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        rclpy.init()
        node, got = Node('marker_a_grab'), []
        node.create_subscription(CompressedImage, source, lambda m: got.append(bytes(m.data)), count)
        try:
            deadline = time.monotonic() + 10. + count / 10
            while len(got) < count and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.2)
        finally:
            node.destroy_node()
            rclpy.shutdown()
        if not got:
            raise SystemExit(f'no frame on {source} (is wrist_live --publish-jpeg running?)')
        return [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in got[:count]]
    from ..vision.daimon_wrist import WristCapture
    cap = WristCapture()
    try:
        return [cap.read()[0] for _ in range(count)]
    finally:
        cap.close()


def load_images(args):
    import cv2
    if args.image:
        images = [cv2.imread(p) for p in args.image]
        if any(im is None for im in images):
            raise SystemExit('cannot read an --image')
        return images
    return grab_images(args.source, args.frames)


def corner_sets(images, marker_id, dictionary):
    """(corners of each frame where the marker was found, those frames)."""
    found = [(detect(im, dictionary).get(marker_id), im) for im in images]
    found = [(c, im) for c, im in found if c is not None]
    return [c for c, _ in found], [im for _, im in found]


def draw_marker(image, camera, T_C_M, side_m, corners=None):
    """Detected corners (yellow) and the solved marker square + axes (x red, y green, normal blue)."""
    import cv2
    out = image.copy()
    obj = marker_object_points(side_m)
    to_c = lambda p: (T_C_M[:3, :3] @ np.asarray(p, float).T).T + T_C_M[:3, 3]
    sq = camera.project(to_c(obj))
    if np.isfinite(sq).all():
        cv2.polylines(out, [sq.astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 1)
    o = camera.project(to_c([[0, 0, 0]]))[0]
    for axis, color in ((0, (0, 0, 255)), (1, (0, 200, 0)), (2, (255, 0, 0))):
        tip = np.zeros(3)
        tip[axis] = side_m
        p = camera.project(to_c([tip]))[0]
        if np.isfinite(np.r_[o, p]).all():
            cv2.line(out, tuple(o.astype(int)), tuple(p.astype(int)), color, 2)
    for u, v in (corners if corners is not None else []):
        cv2.circle(out, (int(round(u)), int(round(v))), 3, (0, 255, 255), 1)
    return out


def zoom(image, center, half=(220, 160), factor=3):
    import cv2
    h, w = image.shape[:2]
    u0 = int(np.clip(center[0] - half[0], 0, w - 2 * half[0]))
    v0 = int(np.clip(center[1] - half[1], 0, h - 2 * half[1]))
    crop = image[v0:v0 + 2 * half[1], u0:u0 + 2 * half[0]]
    return cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def setup(args):
    from ..geometry.corrected_fk import CorrectedArm
    arm = CorrectedArm('left', args.tool_xyzabc)    # only T_F_E and the MDH check; joints are not needed
    camera = load_wrist_camera(arm, args.wrist_calibration)
    # 2026-11-06: work on the bundle's undistorted (110 deg pinhole) image by default; --domain raw for the fisheye one
    return arm, camera.undistorted() if args.domain == 'undistorted' else camera


def work_images(camera, raw_images):
    """Raw frames in the pixel domain of camera (undistorted when it is the pinhole view)."""
    return [camera.undistort(im) for im in raw_images] if isinstance(camera, UndistortedWristCamera) else list(raw_images)


def save_inputs(out, raw_images, images):
    import cv2
    cv2.imwrite(str(out / 'wrist_raw.png'), raw_images[0])
    if images[0] is not raw_images[0]:
        cv2.imwrite(str(out / 'wrist_undistorted.png'), images[0])


def cmd_detect(args):
    import cv2
    _, camera = setup(args)
    raw_images = load_images(args)
    images = work_images(camera, raw_images)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_inputs(out, raw_images, images)
    seen = {}
    for im in images:
        for i, c in detect(im, args.dictionary).items():
            seen.setdefault(i, []).append(c)
    print(f'{len(images)} 帧；识别到的 id：' + (', '.join(f'{i}（{len(c)}/{len(images)} 帧）' for i, c in sorted(seen.items())) or '无'))
    vis = images[0].copy()
    for i, cs in sorted(seen.items()):
        c = np.mean(cs, 0)
        sides = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
        spread = np.max(np.std(np.array(cs), 0)) if len(cs) > 1 else float('nan')
        print(f'  id {i}：中心 ({c[:, 0].mean():.0f}, {c[:, 1].mean():.0f}) px，四边 {sides.round(1).tolist()} px，'
              f'角点跨帧抖动 {spread:.2f} px')
        cv2.polylines(vis, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 1)
        cv2.putText(vis, str(i), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1)
    center = np.mean(list(seen.values())[0][0], 0) if seen else (960, 760)
    cv2.imwrite(str(out / 'detect.png'), vis)
    cv2.imwrite(str(out / 'detect_zoom.png'), zoom(vis, center))
    print('图：', out / 'detect_zoom.png')
    return 0 if seen else 1


def cmd_calibrate(args):
    import cv2
    from ..interfaces.sdk_feedback import load_contact_frame
    target = Path(args.marker)
    if target.exists() and not args.overwrite:
        raise SystemExit(f'{target} exists; pass --overwrite')
    arm, camera = setup(args)
    module = load_module(args.module)
    raw_images = load_images(args)
    images = work_images(camera, raw_images)
    corners, used = corner_sets(images, args.id, args.dictionary)
    if not corners:
        raise SystemExit(f'没有识别到 id {args.id}；先跑 detect 看看')
    side = args.side_mm / 1000
    reference = load_contact_frame(args.reference)['T_E_A']
    T_C_E = inverse(camera.T_F_C) @ arm.T_F_E
    pose = marker_pose(camera, corners, side, images=used, prior_normal=(T_C_E @ reference)[:3, 1])
    T_C_M = pose['T_C_M']
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = target.parent / f'calibration_{stamp}'
    out.mkdir(parents=True, exist_ok=True)
    save_inputs(out, raw_images, images)
    if args.contact_frame:
        # A clicked on this same grasp: T_A_M = inv(T_C_A) @ T_C_M
        T_E_A = load_contact_frame(args.contact_frame)['T_E_A']
        T_C_A = inverse(camera.T_F_C) @ arm.T_F_E @ T_E_A
        T_A_M = inverse(T_C_A) @ T_C_M
        method, inputs = 'clicked_a', dict(contact_frame=str(args.contact_frame))
    else:
        # caliper: the sticker's 90-deg orientation is the one that puts A nearest the reference A
        options = []
        for k in range(4):
            T, info = caliper_T_A_M(args.side_mm, args.left_gap_mm, args.right_gap_mm, args.front_gap_mm,
                                    args.rear_gap_mm, k, args.thickness_mm)
            T_E_A = a_from_marker(camera, arm.T_F_E, T_C_M, T)
            options.append((rotation_deg((inverse(reference) @ T_E_A)[:3, :3]), k, T, info, T_E_A))
        angle, k, T_A_M, info, T_E_A = min(options, key=lambda o: o[0])
        method = 'caliper'
        inputs = dict(left_gap_mm=args.left_gap_mm, right_gap_mm=args.right_gap_mm, front_gap_mm=args.front_gap_mm,
                      rear_gap_mm=args.rear_gap_mm, thickness_mm=args.thickness_mm, quarter_turns=k, derived=info)
        print(f'标记方向：转 {k}×90°（与参考 A 差 {angle:.1f}°；其余方向差 '
              f'{sorted(round(o[0]) for o in options if o[1] != k)}°）；卡尺推出的模块宽度 {info["implied_width_mm"]} mm（应 ≈ 18.2）')
    print(f"标记位姿：{pose['frames']} 帧，外边 RMS {pose['rms_px']:.2f} px（角点 {pose['corner_rms_px']:.2f} px），"
          f"两解差别 {pose['ambiguity']:.1f}×，外边精修移动 {pose['edge_shift_mm']} mm；"
          f"法线与参考 y_A 差 {pose['normal_vs_prior_deg']:.1f}°（另一解 {np.round(pose['other_normal_vs_prior_deg'], 1).tolist()}°）")
    print('T_A_M 与"平贴在夹持段上表面"对比：', describe_T_A_M(T_A_M))
    print('这次夹持的 A 相对参考 A（', args.reference, '）：', change(reference, T_E_A))
    doc = dict(schema=MARKER_SCHEMA, dictionary=args.dictionary, id=args.id, side_mm=args.side_mm, T_A_M=T_A_M.tolist(),
               method=method, inputs=inputs, pixel_domain=args.domain, T_E_A_at_calibration=T_E_A.tolist(), image=str((out / 'wrist_raw.png').resolve()),
               pose=dict(rms_px=round(pose['rms_px'], 3), ambiguity=round(pose['ambiguity'], 2), frames=pose['frames']),
               summary=describe_T_A_M(T_A_M), module=args.module, wrist_calibration=str(args.wrist_calibration),
               created=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), note=args.note or '')
    check = overlay(overlay(images[0], camera, arm.T_F_E, reference, module, (0, 200, 255), 1),
                    camera, arm.T_F_E, T_E_A, module)
    check = draw_marker(check, camera, T_C_M, side, np.mean(corners, 0))
    cv2.imwrite(str(out / 'wrist_check.png'), check)
    cv2.imwrite(str(out / 'wrist_check_zoom.png'),
                overlay_zoom(images[0], camera, arm.T_F_E, [(T_E_A, module, (255, 0, 255))],
                             module_center_px(camera, arm.T_F_E, T_E_A)))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    print('wrote', target, ' 检查图：', out / 'wrist_check_zoom.png', '（细线放大图，品红 = 由标记得到的 A；wrist_check.png 里另有橙 = 参考 A、青 = 标记）')
    return 0


def cmd_measure(args):
    import cv2
    out = Path(args.grasp_dir)
    target = out / 'contact_frame.json'
    if target.exists() and not args.overwrite:
        raise SystemExit(f'{target} exists; pass --overwrite or use a new directory')
    marker = load_marker(args.marker)
    arm, camera = setup(args)
    module = load_module(args.module)
    raw_images = load_images(args)
    images = work_images(camera, raw_images)
    out.mkdir(parents=True, exist_ok=True)
    save_inputs(out, raw_images, images)
    corners, used = corner_sets(images, marker['id'], marker['dictionary'])
    if len(corners) < max(1, MIN_FRAME_FRACTION * len(images)):
        cv2.imwrite(str(out / 'wrist_check.png'), images[0])
        print(f"标记 id {marker['id']} 只在 {len(corners)}/{len(images)} 帧里识别到：不写 contact_frame.json；"
              '检查标记是否被挡、反光或失焦（可先跑 detect）')
        return 1
    side = marker['side_mm'] / 1000
    ref = np.array(marker['T_E_A_at_calibration'], float)
    T_C_E = inverse(camera.T_F_C) @ arm.T_F_E
    pose = marker_pose(camera, corners, side, images=used, prior_normal=(T_C_E @ ref)[:3, 1])
    T_A_M = marker['T_A_M']
    T_free = a_from_marker(camera, arm.T_F_E, pose['T_C_M'], T_A_M)          # 6-DOF, diagnostic only
    free = change(ref, T_free)
    T_E_A, clamp_rms, cov3, pitch_c, shift_c = grasp_constrained(camera, used, arm.T_F_E, ref, T_A_M, side, T_free)
    sigma = dict(pitch_deg=round(float(np.degrees(np.sqrt(cov3[0, 0]))), 3),
                 y_mm=round(float(np.sqrt(cov3[1, 1]) * 1000), 3), z_mm=round(float(np.sqrt(cov3[2, 2]) * 1000), 3))
    delta = change(ref, T_E_A)
    pitch, yaw, roll = free['rotvec_a_deg']
    clamp_ok = abs(free['translation_a_mm'][0]) <= CLAMP_WARN_MM and max(abs(yaw), abs(roll)) <= CLAMP_WARN_DEG
    ok = (clamp_rms <= MAX_RMS_PX and pose['normal_vs_prior_deg'] <= MAX_NORMAL_DEG
          and delta['rot_deg'] <= MAX_CHANGE_DEG)
    print(f"标记 id {marker['id']}：{len(corners)}/{len(images)} 帧，外边 RMS {pose['rms_px']:.2f} px"
          f"（角点 {pose['corner_rms_px']:.2f} px），两解差别 {pose['ambiguity']:.1f}×（法线与标定那次 y_A 差 {pose['normal_vs_prior_deg']:.1f}°），"
          f"外边精修移动 {pose['edge_shift_mm']} mm")
    print(f"夹持约束结果（输出）：相对标定那次 俯仰 {pitch_c:+.2f}°，A 平移 (0, {shift_c[0]:+.2f}, {shift_c[1]:+.2f}) mm（A 系），"
          f"外边 RMS {clamp_rms:.2f} px，1σ {sigma}")
    print(f"自由 6 自由度（仅诊断）：俯仰 {pitch:+.1f}°，偏航 {yaw:+.1f}°，滚转 {roll:+.1f}°，A 平移 {free['translation_a_mm']} mm")
    if not clamp_ok:
        print(f'（6 自由度解的 x_A / 偏航 / 滚转偏离超过 {CLAMP_WARN_MM} mm / {CLAMP_WARN_DEG}°：小标记侧向倾斜看不准，'
              '常见；若检查图外形明显歪，才是模块没夹正）')
    check = overlay(images[0], camera, arm.T_F_E, T_E_A, module, (255, 0, 255) if ok else (0, 0, 255))
    check = draw_marker(check, camera, pose['T_C_M'], side, np.mean(corners, 0))
    cv2.imwrite(str(out / 'wrist_check.png'), check)
    cv2.imwrite(str(out / 'wrist_check_zoom.png'),
                overlay_zoom(images[0], camera, arm.T_F_E, [(T_E_A, module, (255, 0, 255) if ok else (0, 0, 255))],
                             module_center_px(camera, arm.T_F_E, T_E_A)))
    if not ok:
        print(f'未通过质量检查（外边 RMS ≤ {MAX_RMS_PX} px、法线与标定那次 y_A ≤ {MAX_NORMAL_DEG}°、相对标定转动 ≤ {MAX_CHANGE_DEG}°）：'
              '不写 contact_frame.json；'
              f'看 {out / "wrist_check_zoom.png"}')
        return 1
    inputs = dict(method='wrist_aruco', image=str((out / 'wrist_raw.png').resolve()), marker=str(Path(args.marker).resolve()),
                  pixel_domain=args.domain,
                  marker_id=marker['id'], side_mm=marker['side_mm'], frames=len(corners), free_edge_rms_px=round(pose['rms_px'], 3),
                  corner_rms_px=round(pose['corner_rms_px'], 3), edge_shift_mm=pose['edge_shift_mm'],
                  per_frame_corner_rms_px=np.round(pose['per_frame_rms_px'], 3).tolist(), ambiguity=round(pose['ambiguity'], 2),
                  fit='grasp_constrained (pitch, y_A, z_A; x_A / yaw / roll as at calibration)', edge_rms_px=round(clamp_rms, 3),
                  sigma=sigma, change_from_calibration=delta, free_6dof_change=free, free_6dof_clamp_consistent=bool(clamp_ok),
                  T_C_M=pose['T_C_M'].tolist(), wrist_calibration=str(args.wrist_calibration), module=args.module)
    doc = contact_document(T_E_A, tool_xyzabc=args.tool_xyzabc, calib_mode='measure', source='wrist_marker',
                           inputs=inputs, grasp_id=out.name,
                           note=args.note or f"腕部 ArUco 标记 id {marker['id']}，{len(corners)} 帧，RMS {pose['rms_px']:.2f} px")
    print(json.dumps(describe(T_E_A, args.tool_xyzabc), ensure_ascii=False))
    print('wrote', write_document(target, doc, args.overwrite), ' 检查图：', out / 'wrist_check_zoom.png',
          '（细线放大图，品红 = A 下的模块外形；wrist_check.png 里另有青 = 标记）')
    return 0


def cmd_refine_lateral(args):
    """Correct T_A_M's in-plane offset / angle (x_A, yaw) from the module side edges on this grasp,
    and make this grasp the clamp reference. The old marker file is kept next to it."""
    import cv2
    path = Path(args.marker)
    marker = load_marker(path)
    arm, camera = setup(args)
    module = load_module(args.module)
    raw_images = load_images(args)
    images = work_images(camera, raw_images)
    corners, used = corner_sets(images, marker['id'], marker['dictionary'])
    if not corners:
        raise SystemExit('没有识别到标记')
    side = marker['side_mm'] / 1000
    ref = np.array(marker['T_E_A_at_calibration'], float)
    T_C_E = inverse(camera.T_F_C) @ arm.T_F_E
    pose = marker_pose(camera, corners, side, images=used, prior_normal=(T_C_E @ ref)[:3, 1])
    T_free = a_from_marker(camera, arm.T_F_E, pose['T_C_M'], marker['T_A_M'])
    T0, rms0, _, pitch, shift = grasp_constrained(camera, used, arm.T_F_E, ref, marker['T_A_M'], side, T_free)
    T1, dx, yaw, rms, inl = lateral_fit(camera, used, arm.T_F_E, T0, module)
    print(f'侧边拟合：x_A {dx:+.2f} mm，偏航 {yaw:+.2f}°；侧边 RMS {rms:.2f} px，内点 {inl:.0%}')
    D = inverse(T0) @ T1                       # A moves by D with the marker fixed: T_A_M <- inv(D) @ T_A_M
    T_A_M = inverse(D) @ marker['T_A_M']
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = path.parent / f'lateral_{stamp}'
    out.mkdir(parents=True, exist_ok=True)
    save_inputs(out, raw_images, images)
    center = module_center_px(camera, arm.T_F_E, T1)
    cv2.imwrite(str(out / 'before_zoom.png'), overlay_zoom(used[0], camera, arm.T_F_E, [(T0, module, (255, 0, 255))], center))
    cv2.imwrite(str(out / 'after_zoom.png'), overlay_zoom(used[0], camera, arm.T_F_E, [(T1, module, (255, 0, 255))], center))
    print('T_A_M 修正后：', describe_T_A_M(T_A_M), ' 图：', out / 'before_zoom.png', out / 'after_zoom.png')
    if rms > MAX_RMS_PX or inl < .6 or abs(dx) > 4 or abs(yaw) > 5:
        print('侧边拟合不可信（RMS / 内点 / 修正量超限）：不改标记文件')
        return 1
    backup = path.with_name(f'{path.stem}_before_lateral_{stamp}.json')
    backup.write_text(path.read_text())
    doc = json.loads(path.read_text())
    doc.update(T_A_M=T_A_M.tolist(), T_E_A_at_calibration=T1.tolist(), summary=describe_T_A_M(T_A_M),
               lateral_refinement=dict(x_mm=round(dx, 3), yaw_deg=round(yaw, 3), side_rms_px=round(rms, 3),
                                       inlier_fraction=round(inl, 3), image=str((out / 'wrist_raw.png').resolve()),
                                       previous=str(backup), created=stamp))
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    print('wrote', path, '（旧文件：', backup, '）')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--image', nargs='+', help='existing raw wrist image(s) instead of grabbing')
    common.add_argument('--source', default='camera', help="'camera' or a CompressedImage topic (/omi/wrist/color/jpeg)")
    common.add_argument('--frames', type=int, default=FRAMES, help='frames to grab and average')
    common.add_argument('--module', default=str(DEFAULT_MODULE))
    common.add_argument('--wrist-calibration', default=str(WRIST_DIR))
    common.add_argument('--tool-xyzabc', type=float, nargs=6, default=DEFAULT_TOOL_XYZABC)
    common.add_argument('--overwrite', action='store_true')
    common.add_argument('--note')
    common.add_argument('--domain', choices=('undistorted', 'raw'), default='undistorted',
                        help='pixel domain to detect / fit in (images are always grabbed and saved raw)')
    d = sub.add_parser('detect', parents=[common], help='grab frames and report detected markers')
    d.add_argument('out')
    d.add_argument('--dictionary', default=DICTIONARY)
    d.set_defaults(fn=cmd_detect)
    c = sub.add_parser('calibrate', parents=[common], help='T_A_M of a stuck marker -> marker file')
    c.add_argument('marker', nargs='?', default=DEFAULT_MARKER)
    c.add_argument('--id', type=int, required=True)
    c.add_argument('--side-mm', type=float, required=True, help='measured outer black square')
    c.add_argument('--dictionary', default=DICTIONARY)
    c.add_argument('--contact-frame', help='A clicked (wrist_a.py) on this same grasp, instead of caliper gaps')
    c.add_argument('--left-gap-mm', type=float, nargs='+', help='left (+x_A) side face to the marker: 1 value or front, rear')
    c.add_argument('--right-gap-mm', type=float, nargs='+', help='right side face to the marker: 1 value or front, rear')
    c.add_argument('--front-gap-mm', type=float, help='module front edge (A) to the marker front edge')
    c.add_argument('--rear-gap-mm', type=float, help='module rear face to the marker rear edge')
    c.add_argument('--thickness-mm', type=float, default=THICKNESS_MM, help='sticker thickness above the top face')
    c.add_argument('--reference', default=REFERENCE, help='contact_frame.json used to pick the 90-deg orientation and to compare')
    c.set_defaults(fn=cmd_calibrate)
    r = sub.add_parser('refine-lateral', parents=[common], help='fix T_A_M x / yaw from the module side edges')
    r.add_argument('--marker', default=DEFAULT_MARKER)
    r.set_defaults(fn=cmd_refine_lateral)
    m = sub.add_parser('measure', parents=[common], help='marker -> GRASP_DIR/contact_frame.json')
    m.add_argument('grasp_dir')
    m.add_argument('--marker', default=DEFAULT_MARKER)
    m.set_defaults(fn=cmd_measure)
    args = p.parse_args(argv)
    if args.cmd == 'calibrate' and not args.contact_frame and not (args.left_gap_mm and args.right_gap_mm):
        p.error('calibrate needs --contact-frame, or --left-gap-mm and --right-gap-mm with --front-gap-mm or --rear-gap-mm')
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
