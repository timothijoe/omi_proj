"""Automatic per-grasp A from one wrist frame: align the module outline to image edges (no clicks).

Needs a reference: a wrist image + A for this module measured by clicking (wrist_a.py). The robot
must be at the same pose (Home) as for the reference, since the edge profiles include the background.

RAPiD / moving-edges style: sample points along the model edges (front top edge, top side edges,
silver/black boundary 70.5 mm back) -> along each projected edge normal find the offset whose
brightness profile best matches the reference image's (NCC) -> least squares on the normal
distances -> repeat with a smaller window.

Regrasp model (grasp_fit): the parallel fingers clamp the side faces, so only the pitch about x_A,
y_A and z_A change; a grid of starts over those three, best mean NCC wins. The absolute fit is
biased by model/outline differences (and depth is weakly seen along this near-axial view), so the
result is the reference A moved by the change measured between the reference and the new image
(relative_fit). 2026-11-05 checks: same-grasp images agree within 0.4 mm / 0.07 deg; starts off by
2 deg / 3-4 mm all converge within 0.13 mm; the module's shift between morning and afternoon
(1.9 deg, 2.3 mm) is tracked visibly.

  python -m attention_insertion.annotation.wrist_a_auto local/grasps/ep_<time> \
      [--image wrist_raw.png | --source camera | --source /omi/wrist/color/jpeg]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..geometry.cameras import WRIST_DIR, load_wrist_camera
from ..geometry.module import DEFAULT_MODULE, load_module
from ..geometry.se3 import inverse, so3_exp
from .contact_frame import DEFAULT_TOOL_XYZABC, contact_document, describe, write_document
from .wrist_a import levenberg_marquardt, overlay, perturb, grab_image

REFERENCE = 'local/grasps/ep_20261105_151806'
WINDOWS_PX = (16, 10, 6, 4, 3)
PRIOR_SIGMA_MM, PRIOR_SIGMA_DEG = 10., 5.
DEPTH_SIGMA_MM = 2.
STARTS, START_SPREAD_DEG, START_SPREAD_MM = 30, 2., 3.
GRASP_FREE_DEG, GRASP_FREE_MM, FIXED_DEG, FIXED_MM = 40., 60., .05, .05
PROFILE_HALF_PX, MIN_NCC = 6., .6
GRASP_RANGE_DEG, GRASP_RANGE_Y_MM, GRASP_RANGE_Z_MM = 30., 12., 20.   # accepted change vs the reference grasp
GRIP_PIVOT_MM = (0., 2.2, -64.)     # A frame: middle of the grip segment, where the fingers clamp
FINE_MIN_NCC = .75
FIRST_EDGES = ('front', 'left_insert', 'left_front', 'right_insert', 'right_front')
FIRST_FRAC, FIRST_MIN_GRAD = .45, 40.     # 'first edge' = first local max >= 45 % of the strongest on that normal
INSIDE_PX, INSIDE_SIGMA = np.arange(1.5, 6.1, 1.5), 25.   # module-side brightness samples (px) and tolerance (grey levels)
MAX_RMS_PX, MIN_INLIERS, MIN_SCORE = 2.5, .6, .6     # quality gate (score: mean edge-profile NCC; ~0.7 after a 25 deg tilt)


def model_edges(module):
    """3D edge segments (A frame, metres) that show up as image edges from the wrist."""
    kp = {k: v for k, v in module['keypoints'].items()}
    top_front, top_grip = .00475, .00785
    segs = [('front', kp['front_top_left'], kp['front_top_right']),
            ('silver_end', kp['silver_end_left'], kp['silver_end_right'])]
    for side, x in (('left', .0091), ('right', -.0091)):
        # the 1.1 mm side rails are not recessed (2026-11-06): the side edges run at top_front to the front
        segs += [(f'{side}_insert', [x, top_front, -.0005], [x, top_front, -.004]),
                 (f'{side}_front', [x, top_front, -.004], [x, top_front, -.0529]),
                 (f'{side}_grip', [x, top_grip, -.0529], [x, top_grip, -.0700])]
    return [(n, np.asarray(a, float), np.asarray(b, float)) for n, a, b in segs]


INWARD = dict(front=(0, 0, -1), silver_end=(0, 0, 1), left=(-1, 0, 0), right=(1, 0, 0))


def samples(module, spacing_m=.002):
    """(names, points (n, 3), directions (n, 3), inward (n, 3): towards the module's top face) along the model edges."""
    names, pts, dirs, inward = [], [], [], []
    for name, a, b in model_edges(module):
        n = max(2, int(np.linalg.norm(b - a) / spacing_m))
        for f in (np.arange(n) + .5) / n:
            names.append(name)
            pts.append(a + f * (b - a))
            dirs.append((b - a) / np.linalg.norm(b - a))
            inward.append(INWARD[name.split('_')[0] if name.split('_')[0] in INWARD else name])
    return names, np.array(pts), np.array(dirs), np.array(inward, float)


def smoothed(image):
    import cv2
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)


def gradients(image):
    import cv2
    gray = smoothed(image)
    return cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)


def bilinear(img, uv):
    import cv2
    uv = np.asarray(uv, np.float32).reshape(-1, 2)
    n, cols = len(uv), 1024                  # remap maps must stay below 32767 rows / cols
    pad = np.zeros((-n % cols, 2), np.float32)
    grid = np.vstack([uv, pad]).reshape(-1, cols, 2)
    return cv2.remap(img, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderValue=0).ravel()[:n]


class EdgeFit:
    def __init__(self, module, camera, T_F_E):
        self.module, self.camera = module, camera
        self.T_C_E = inverse(camera.T_F_C) @ T_F_E
        self.names, self.P, self.D, self.I = samples(module)
        self.first_mask = np.array([n in FIRST_EDGES for n in self.names])

    def project(self, T_E_A, extra=None):
        """Pixels of the samples and unit image normals at T_E_A."""
        T = self.T_C_E @ T_E_A
        to_c = lambda p: (T[:3, :3] @ p.T).T + T[:3, 3]
        uv = self.camera.project(to_c(self.P))
        uv2 = self.camera.project(to_c(self.P + .0005 * self.D))
        t = uv2 - uv
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.c_[-t[:, 1], t[:, 0]]
        # orient each normal towards the module's top face, so +normal is always the module side
        inside = self.camera.project(to_c(self.P + .001 * self.I)) - uv
        flip = np.where(np.einsum('ij,ij->i', inside, nrm) < 0, -1., 1.)
        return uv, nrm * flip[:, None]

    def signs(self, image, T_E_A):
        """What each sample looks like in a reference image at a known A: the gradient sign along its
        normal and the brightness profile across the edge (PROFILE_HALF_PX each side). Matching the
        profile tells the silver/black boundary from the printed text or shadow lines next to it."""
        gx, gy = gradients(image)
        uv, nrm = self.project(T_E_A)
        g = bilinear(gx, uv) * nrm[:, 0] + bilinear(gy, uv) * nrm[:, 1]
        k = np.arange(-PROFILE_HALF_PX, PROFILE_HALF_PX + .25, .5)
        pts = uv[:, None, :] + k[None, :, None] * nrm[:, None, :]
        profiles = bilinear(smoothed(image), pts.reshape(-1, 2)).reshape(len(uv), -1)
        inside = bilinear(smoothed(image), (uv[:, None, :] + INSIDE_PX[None, :, None] * nrm[:, None, :]).reshape(-1, 2))
        return dict(sign=np.sign(g), gabs=np.maximum(np.abs(g), 1.), profiles=profiles,
                    inside=inside.reshape(len(uv), -1).mean(1))

    def search(self, gx, gy, uv, nrm, window, sign=None, gray=None, mode='ncc'):
        """Offset along the normal to the best edge and its strength: with reference profiles, the offset
        whose brightness profile correlates best (NCC); otherwise the strongest gradient of the
        expected sign."""
        steps = np.arange(-window, window + .5, .5)
        pts = uv[:, None, :] + steps[None, :, None] * nrm[:, None, :]
        if mode == 'mixed':
            # edges whose outside is the socket / housing (changes when the module slides or pitches):
            # first clear edge met going outwards from inside the module; edges with module or
            # fingers on both sides (silver/black boundary, grip sides): reference profile NCC
            off, strength = self.search(gx, gy, uv, nrm, window, sign, gray, 'ncc')
            m = self.first_mask
            g = np.abs(bilinear(gx, pts[m].reshape(-1, 2)) * np.repeat(nrm[m, 0], len(steps))
                       + bilinear(gy, pts[m].reshape(-1, 2)) * np.repeat(nrm[m, 1], len(steps))).reshape(m.sum(), -1)
            thr = np.maximum(FIRST_FRAC * g.max(1, keepdims=True), FIRST_MIN_GRAD)
            peak = (g >= thr) & (g >= np.roll(g, 1, 1)) & (g >= np.roll(g, -1, 1))
            idx = np.where(peak.any(1), len(steps) - 1 - np.argmax(peak[:, ::-1], axis=1), np.argmax(g, axis=1))
            off, strength = off.copy(), strength.copy()
            off[m] = steps[idx]
            strength[m] = np.minimum(g[np.arange(m.sum()), idx] / sign['gabs'][m], 1.)
            return off, strength
        if mode == 'inside':
            # any-polarity edge whose module side looks like the module did in the reference image;
            # the outside (background) is ignored: it changes when the module pitches or slides
            g = np.abs(bilinear(gx, pts.reshape(-1, 2)) * np.repeat(nrm[:, 0], len(steps))
                       + bilinear(gy, pts.reshape(-1, 2)) * np.repeat(nrm[:, 1], len(steps))).reshape(len(uv), -1)
            q = pts[:, :, None, :] + INSIDE_PX[None, None, :, None] * nrm[:, None, None, :]
            m = bilinear(gray, q.reshape(-1, 2)).reshape(len(uv), len(steps), -1).mean(2)
            g = g * np.exp(-((m - sign['inside'][:, None]) / INSIDE_SIGMA) ** 2)
            k = np.argmax(g, axis=1)
            return steps[k], g[np.arange(len(uv)), k]
        if mode == 'ncc' and isinstance(sign, dict) and gray is not None:
            ref = sign['profiles']
            k = np.arange(-PROFILE_HALF_PX, PROFILE_HALF_PX + .25, .5)
            pts = uv[:, None, None, :] + (steps[None, :, None, None] + k[None, None, :, None]) * nrm[:, None, None, :]
            prof = bilinear(gray, pts.reshape(-1, 2)).reshape(len(uv), len(steps), len(k))
            a = prof - prof.mean(2, keepdims=True)
            b = (ref - ref.mean(1, keepdims=True))[:, None, :]
            ncc = (a * b).sum(2) / np.maximum(np.sqrt((a * a).sum(2) * (b * b).sum(2)), 1e-6)
            j = np.argmax(ncc, axis=1)
            return steps[j], ncc[np.arange(len(uv)), j]
        if isinstance(sign, dict):
            sign = sign['sign']
        pts = uv[:, None, :] + steps[None, :, None] * nrm[:, None, :]
        g = (bilinear(gx, pts.reshape(-1, 2)) * np.repeat(nrm[:, 0], len(steps))
             + bilinear(gy, pts.reshape(-1, 2)) * np.repeat(nrm[:, 1], len(steps))).reshape(len(uv), -1)
        if sign is not None:
            g = g * sign[:, None]
        else:
            g = np.abs(g)
        k = np.argmax(g, axis=1)
        return steps[k], g[np.arange(len(uv)), k]

    def fit(self, image, T_E_A_prior, sign=None, windows=WINDOWS_PX, prior_sigma_mm=PRIOR_SIGMA_MM,
            prior_sigma_deg=PRIOR_SIGMA_DEG, depth_sigma_mm=DEPTH_SIGMA_MM, start=None, scale=None, mode='ncc'):
        """depth_sigma_mm: extra prior on A's shift along the camera's optical axis. The view is nearly
        along the insertion axis, so depth only shows as the module's apparent size (~50 px wide:
        1 px ~ 5 mm) and drifts with the start pose; the other directions are well observed."""
        gx, gy = gradients(image)
        gray = smoothed(image)
        use_ncc = mode in ('ncc', 'mixed') and isinstance(sign, dict)
        if mode == 'gradient' and isinstance(sign, dict):
            sign = sign['sign']        # gradient search with the reference polarity
        if scale is None:
            scale = np.r_[[np.radians(prior_sigma_deg)] * 3, [prior_sigma_mm / 1000] * 3]
        R_CA = (self.T_C_E @ T_E_A_prior)[:3, :3]
        depth_axis = R_CA.T[:, 2]            # camera z expressed in the prior A frame
        x = np.zeros(6) if start is None else np.asarray(start, float)   # start; the prior stays at T_E_A_prior
        h, w = gx.shape
        for window in windows:
            uv, nrm = self.project(perturb(T_E_A_prior, x))
            ok = np.isfinite(uv).all(1) & (uv[:, 0] > window) & (uv[:, 0] < w - window) \
                & (uv[:, 1] > window) & (uv[:, 1] < h - window)
            off, strength = self.search(gx, gy, uv, nrm, window, sign, gray, mode)
            # weak or edge-of-window responses are not edges of the module
            weak = MIN_NCC if use_ncc else .25 * np.median(strength[ok])
            good = ok & (strength > weak) & (np.abs(off) < window - .25)
            target, normal = uv + off[:, None] * nrm, nrm

            def residual(delta, good=good, target=target, normal=normal):
                p, _ = self.project(perturb(T_E_A_prior, delta))
                r = np.einsum('ij,ij->i', p[good] - target[good], normal[good])
                r = np.clip(r, -window, window) / 1.
                depth = [] if depth_sigma_mm is None else [delta[3:] @ depth_axis / (depth_sigma_mm / 1000)]
                return np.r_[np.nan_to_num(r, nan=window), delta / scale, depth]

            dx, _ = levenberg_marquardt(lambda d, x0=x: residual(x0 + d), scale)
            x = x + dx
        uv, nrm = self.project(perturb(T_E_A_prior, x))
        off, strength = self.search(gx, gy, uv, nrm, 3., sign, gray, mode)
        inlier = (np.abs(off) < 2.5) & (strength > (MIN_NCC if use_ncc else 0))
        rms = float(np.sqrt(np.mean(off[inlier] ** 2))) if inlier.any() else float('inf')
        # edge support: signed gradient right at the projected outline (robust to a few bad samples)
        score = float(np.mean(np.minimum(strength * inlier, np.percentile(strength, 90))))
        per_edge = {}
        for name in dict.fromkeys(self.names):
            m = np.array(self.names) == name
            per_edge[name] = dict(inliers=round(float(inlier[m].mean()), 2),
                                  mean_offset_px=round(float(off[m][inlier[m]].mean()), 2) if inlier[m].any() else None)
        return dict(T_E_A=perturb(T_E_A_prior, x), x=x, score=score, rms_px=rms, inlier_fraction=float(inlier.mean()),
                    per_edge=per_edge,
                    shift_from_prior=dict(rot_deg=float(np.degrees(np.linalg.norm(x[:3]))),
                                          translation_a_mm=(x[3:] * 1000).round(3).tolist()))


def pivot_start(rx, ty, tz, pivot):
    """Delta (rotvec, translation in A) for a pitch rx about the finger pivot plus a shift (0, ty, tz)."""
    R = so3_exp([rx, 0., 0.])
    return np.r_[rx, 0., 0., pivot - R @ pivot + [0., ty, tz]]


def pivot_shift(x, pivot):
    """(pitch deg, shift (3,) mm) of a delta, the shift measured at the finger pivot."""
    R = so3_exp(x[:3])
    return float(np.degrees(x[0])), (x[3:] - (pivot - R @ pivot)) * 1000


def grasp_fit(fit, image, T_ref, sign):
    """Regrasp model: the parallel fingers clamp the side faces, so x_A, the roll about z_A and the yaw
    about y_A stay as in T_ref; the module can pitch about the finger axis (pivot in the grip
    segment; ~25 deg seen when tipped by hand, 2026-11-05) and shift up/down and in/out.

    1. coarse: grid over pitch (+-30 deg, 3 deg steps) / up / in, each refined with two edge
       searches that do not depend on the background (reference polarity, and module-side brightness);
    2. the best distinct coarse results (and the reference itself) are refined with the reference
       brightness profiles (NCC); the highest NCC wins. Coarse scores alone picked wrong edges
       (the socket opening's top edge when the module was pushed in), NCC alone cannot reach a large pitch.
    """
    scale = np.r_[np.radians(GRASP_FREE_DEG), np.radians(FIXED_DEG), np.radians(FIXED_DEG),
                  FIXED_MM / 1000, GRASP_FREE_MM / 1000, GRASP_FREE_MM / 1000]
    pivot = np.asarray(GRIP_PIVOT_MM) / 1000

    def in_range(x):
        pitch, shift = pivot_shift(x, pivot)
        return abs(pitch) <= GRASP_RANGE_DEG and abs(shift[1]) <= GRASP_RANGE_Y_MM and abs(shift[2]) <= GRASP_RANGE_Z_MM

    picks = [np.zeros(6)]
    for mode, keep in (('gradient', 6), ('inside', 6)):
        coarse = []
        for rx in np.radians(np.arange(-GRASP_RANGE_DEG, GRASP_RANGE_DEG + .1, 3.)):
            for ty in (-.004, 0., .004):
                for tz in (-.008, 0., .008):
                    r = fit.fit(image, T_ref, sign, start=pivot_start(rx, ty, tz, pivot), scale=scale,
                                depth_sigma_mm=None, windows=(12, 8, 5, 3), mode=mode)
                    if in_range(r['x']):
                        coarse.append(r)
        added = 0
        for r in sorted(coarse, key=lambda r: -r['score']):
            if all(abs(np.degrees(r['x'][0] - q[0])) > 1.5 or np.abs(r['x'][3:] - q[3:]).max() > .0015 for q in picks):
                picks.append(r['x'])
                added += 1
                if added == keep:
                    break
    finals = [fit.fit(image, T_ref, sign, start=x0, scale=scale, depth_sigma_mm=None, windows=(6, 4, 3, 3), mode='ncc')
              for x0 in picks]
    finals = [r for r in finals if in_range(r['x'])]
    if not finals:
        return None
    result = max(finals, key=lambda r: r['score'])
    result['stage'] = 'candidates+ncc'
    result['ncc_score'] = result['score']
    result['pitch_deg'], shift = pivot_shift(result['x'], pivot)
    result['pivot_shift_mm'] = shift.round(2).tolist()
    return result


def robust_fit(fit, image, T_ref, sign, starts=STARTS, seed=0):
    """Best-supported of several fits started around T_ref (one bad edge match can derail a single fit)."""
    rng = np.random.default_rng(seed)
    deltas = [np.zeros(6)] + [np.r_[rng.normal(0, np.radians(START_SPREAD_DEG), 3), rng.normal(0, START_SPREAD_MM / 1000, 3)]
                              for _ in range(starts - 1)]
    fits = [fit.fit(image, T_ref, sign, start=d) for d in deltas]
    return max(fits, key=lambda r: r['score'])


def relative_fit(fit, reference_image, image, T_ref, sign):
    """A for the new image as the reference A moved by the edge-measured change of the module.

    The absolute edge fit is biased (2026-11-05: 7 mm / 13 mm away from the clicked A on the same
    image, both within 1-2 px: the near-axial monocular view hardly sees height/depth, and the box
    model differs from the real outline). The bias is the same on both images, so only the
    change M = T_new_fit @ inv(T_ref_fit) (a rigid motion of the module in E) is applied.
    """
    ref_fit = fit.fit(reference_image, T_ref, sign)          # ~identity: the reference A was measured on it
    new_fit = grasp_fit(fit, image, T_ref, sign)
    if new_fit is None:
        return None
    M = new_fit['T_E_A'] @ inverse(ref_fit['T_E_A'])
    T = M @ T_ref
    D = inverse(T_ref) @ T
    new_fit.update(T_E_A=T, reference_fit_rms_px=ref_fit['rms_px'],
                   shift_from_prior=dict(rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))),
                                         translation_a_mm=(D[:3, 3] * 1000).round(3).tolist()))
    return new_fit


def banner(image, text, color):
    import cv2
    out = image.copy()
    cv2.putText(out, text, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 8)
    cv2.putText(out, text, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, color, 3)
    return out


def main(argv=None):
    import cv2
    from ..geometry.corrected_fk import CorrectedArm
    from ..interfaces.sdk_feedback import load_contact_frame
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('grasp_dir')
    p.add_argument('--reference', default=REFERENCE,
                   help='directory with contact_frame.json + wrist_raw.png of an earlier (clicked) measurement')
    p.add_argument('--image', help='existing raw wrist image instead of grabbing one')
    p.add_argument('--source', default='camera', help="'camera' or a CompressedImage topic (/omi/wrist/color/jpeg)")
    p.add_argument('--module', default=str(DEFAULT_MODULE))
    p.add_argument('--wrist-calibration', default=str(WRIST_DIR))
    p.add_argument('--tool-xyzabc', type=float, nargs=6, default=DEFAULT_TOOL_XYZABC)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--note')
    args = p.parse_args(argv)
    out = Path(args.grasp_dir)
    target = out / 'contact_frame.json'
    if target.exists() and not args.overwrite:
        raise SystemExit(f'{target} exists; pass --overwrite or use a new directory')
    out.mkdir(parents=True, exist_ok=True)
    module = load_module(args.module)
    arm = CorrectedArm('left', args.tool_xyzabc)
    camera = load_wrist_camera(arm, args.wrist_calibration)
    ref = Path(args.reference)
    T_ref = load_contact_frame(ref / 'contact_frame.json')['T_E_A']
    fit = EdgeFit(module, camera, arm.T_F_E)
    sign = fit.signs(cv2.imread(str(ref / 'wrist_raw.png')), T_ref)
    image = cv2.imread(args.image) if args.image else grab_image(args.source)
    if image is None:
        raise SystemExit('no wrist image')
    cv2.imwrite(str(out / 'wrist_raw.png'), image)
    r = relative_fit(fit, cv2.imread(str(ref / 'wrist_raw.png')), image, T_ref, sign)
    if r is None:
        cv2.imwrite(str(out / 'wrist_check.png'), banner(image, 'NO FIT', (0, 0, 255)))
        print('没有找到合理的模块位姿（超出允许范围）：不写 contact_frame.json；改用 wrist-a 手动点选')
        return 1
    ok = r['rms_px'] <= MAX_RMS_PX and r['inlier_fraction'] >= MIN_INLIERS and r['ncc_score'] >= MIN_SCORE
    print(f"边缘对齐（{r['stage']}）：NCC {r['ncc_score']:.2f}，RMS {r['rms_px']:.2f} px，内点 {r['inlier_fraction']:.0%}；"
          f"俯仰 {r['pitch_deg']:+.1f}°，夹持点处平移 {r['pivot_shift_mm']} mm（A 系）")
    print('各边：', json.dumps(r['per_edge'], ensure_ascii=False))
    check = overlay(image, camera, arm.T_F_E, r['T_E_A'], module, (255, 0, 255) if ok else (0, 0, 255))
    cv2.imwrite(str(out / 'wrist_check.png'), check if ok else banner(check, 'FAILED', (0, 0, 255)))
    if not ok:
        print(f'未通过质量检查（NCC ≥ {MIN_SCORE}、RMS ≤ {MAX_RMS_PX} px、内点 ≥ {MIN_INLIERS:.0%}）：不写 contact_frame.json（检查图里红框 = 失败的拟合）。'
              f'看 {out / "wrist_check.png"}；可改用 wrist-a 手动点选')
        return 1
    inputs = dict(method='wrist_edge_alignment', image=str((out / 'wrist_raw.png').resolve()),
                  reference=str(ref.resolve()), module=args.module, wrist_calibration=str(args.wrist_calibration),
                  stage=r['stage'], ncc_score=round(r['ncc_score'], 3), pitch_deg=round(r['pitch_deg'], 2),
                  pivot_shift_mm=r['pivot_shift_mm'], rms_px=round(r['rms_px'], 3), inlier_fraction=round(r['inlier_fraction'], 3),
                  per_edge=r['per_edge'], shift_from_reference=r['shift_from_prior'])
    doc = contact_document(r['T_E_A'], tool_xyzabc=args.tool_xyzabc, calib_mode='measure', source='wrist_edges',
                           inputs=inputs, grasp_id=out.name,
                           note=args.note or f"腕部边缘自动对齐，RMS {r['rms_px']:.2f} px，参考 {ref.name}")
    print(json.dumps(describe(r['T_E_A'], args.tool_xyzabc), ensure_ascii=False))
    print('wrote', write_document(target, doc, args.overwrite), ' 检查图：', out / 'wrist_check.png',
          '（品红 = 自动 A）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
