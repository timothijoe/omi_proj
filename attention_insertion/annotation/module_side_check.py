"""Independent long-side observations for the printed-marker grasp estimate (native pixels)."""
import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

# The original body fit searches four pixels on either side of the prediction.
LOCAL_SEARCH_PX = 4.


def side_band(sign, z_bounds):
    z = np.linspace(*z_bounds, 32)
    # Coordinates in the measured module geometry, converted to A by the caller.
    points = np.column_stack((np.full_like(z, sign*9.1), np.full_like(z,4.75), z)) * .001
    mid = points.copy()
    mid[:, 0] = 0.
    return points, mid


def observed_side(gray, uv, mid):
    tangent = uv[-1] - uv[0]
    length = np.linalg.norm(tangent)
    if length < 2:
        return None
    normal = np.array([-tangent[1], tangent[0]]) / length
    if normal @ (uv.mean(0) - mid.mean(0)) < 0:
        normal = -normal
    offsets = np.arange(-17., 17.01, .25)
    samples = uv[:, None, :] + offsets[None, :, None] * normal
    h, w = gray.shape
    if np.any(samples < 0) or np.any(samples >= [w-1, h-1]):
        return None
    values = cv2.remap(gray, samples[:, :, 0].astype('f'), samples[:, :, 1].astype('f'), cv2.INTER_LINEAR)
    gradient = (values[:, 6:] - values[:, :-6]) / 1.5
    distance = offsets[3:-3]
    median = np.median(gradient, axis=0)
    strength = abs(median)
    peaks = np.flatnonzero((strength[1:-1] >= strength[:-2]) & (strength[1:-1] > strength[2:]) & (strength[1:-1] >= 3.)) + 1
    if not len(peaks):
        return None
    best = peaks[strength[peaks].argmax()]
    rivals = peaks[abs(distance[peaks]-distance[best]) >= 2.5]
    if (abs(distance[best]) >= 15 or np.mean(gradient[:, best]*np.sign(median[best]) >= 2.) < .7
            or np.any(strength[rivals] >= .8*strength[best])):
        return None
    return normal, float(distance[best])


def yaw_pose(initial, pivot, degrees):
    pose = initial.copy()
    pose[:3, :3] = initial[:3, :3] @ Rotation.from_euler('y', degrees, degrees=True).as_matrix()
    pose[:3, 3] += (initial[:3, :3] - pose[:3, :3]) @ pivot
    return pose


def observe_band(images, pose, project, z_bounds):
    lines = []
    for camera, img in images.items():
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype('f')
        for sign in (-1, 1):
            points, mid = side_band(sign, z_bounds)
            pixels = project(pose, points, camera)
            observation = observed_side(gray, pixels, project(pose, mid, camera))
            if observation is not None:
                normal, offset = observation
                lines.append((camera, sign, points, normal, pixels + normal*offset, offset))
    return lines


# A coherent displacement on both borders can be visible below the four-pixel
# capture radius of an individual body-fit sample.
FRONT_TOLERANCE_PX = 2.5


def consistent_sides(images, pose, project, pivot, band):
    rotated = yaw_pose(pose, pivot, 1.)
    estimates = []
    head = {camera: image for camera, image in images.items() if camera != 'wrist'}
    observed = wrist_silhouettes(images['wrist'], pose, project, band)
    observed.extend(observe_band(head, pose, project, band))
    for line in observed:
        cam, _, points, normal, _, offset = line
        projected = project(pose, points, cam)
        derivative = np.median((project(rotated, points, cam) - projected) @ normal)
        if abs(derivative) >= .5:
            estimates.append((line, offset / derivative))
    wrist = [(line, angle) for line, angle in estimates if line[0] == 'wrist']
    if len(wrist) != 2 or wrist[0][1] * wrist[1][1] <= 0:
        return [], 0.
    center = float(np.mean([angle for _, angle in wrist]))
    lines = [line for line, angle in estimates if angle * center > 0 and abs(angle-center) <= 1.2]
    if sum(line[0] == 'wrist' for line in lines) != 2 or not any(line[0] != 'wrist' for line in lines):
        return [], 0.
    return lines, center


def wrist_silhouettes(image, pose, project, band):
    """Track the bright metal to darker exterior across rows; ignore opposite-polarity seams."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    lines = []
    for sign in (-1, 1):
        points, mid = side_band(sign, band)
        uv = project(pose, points, 'wrist')
        tangent = uv[-1]-uv[0]
        length = np.linalg.norm(tangent)
        if length < 2.:
            continue
        normal = np.array([-tangent[1], tangent[0]])/length
        if normal @ (uv.mean(0)-project(pose, mid, 'wrist').mean(0)) < 0:
            normal = -normal
        distance = np.arange(-10., 10.01, .25)
        samples = uv[:, None] + distance[None, :, None]*normal
        if np.any(samples < 0) or np.any(samples >= np.array(gray.shape[::-1])-1):
            continue
        values = cv2.remap(gray, samples[:,:,0].astype('f'), samples[:,:,1].astype('f'), cv2.INTER_LINEAR)
        # The narrow dark streak along the right-hand metal surface has two flanks.
        # Pick an outward falling flank that remains at the exterior brightness.
        contrast = values[:,:-8]-values[:,8:]
        peaks = np.zeros_like(contrast, dtype=bool)
        peaks[:,1:-1] = (contrast[:,1:-1] >= contrast[:,:-2]) & (contrast[:,1:-1] > contrast[:,2:])
        exterior = np.median(values[:,-5:], axis=1)
        beyond = np.minimum(np.arange(contrast.shape[1])+16, values.shape[1]-1)
        peaks &= abs(values[:,beyond]-exterior[:,None]) <= 12
        peaks &= contrast >= np.maximum(8., .45*contrast.max(axis=1,keepdims=True))
        peaks &= abs(distance[None,4:-4])<8.75
        strong = peaks.any(axis=1)
        if strong.sum() <= len(uv)//2:
            continue
        last = peaks.shape[1]-1-np.argmax(peaks[:,::-1],axis=1)
        offsets = distance[4:-4][last]
        offset = float(np.median(offsets[strong]))
        keep = strong & (abs(offsets-offset)<=1.5)
        if keep.sum() > len(uv)//2:
            lines.append(('wrist', sign, points[keep], normal, uv[keep]+offsets[keep,None]*normal, offset))
    return lines


def moderate_front(images, pose, project, pivot):
    lines, _ = consistent_sides(images, pose, project, pivot, (-6., -17.))
    evidence = [line for line in lines if abs(line[-1]) >= 2.]
    if sum(l[0] == 'wrist' for l in evidence) != 2 or not any(l[0] != 'wrist' for l in evidence):
        return []
    return evidence


def discrepant_front(images, pose, project, pivot):
    # This front band does not participate in the initializer. Only proceed on a
    # coherent yaw discrepancy seen on both wrist sides and in a second camera.
    plus = yaw_pose(pose, pivot, 1.)
    evidence = []
    yaw_signs = []
    for line in observe_band(images, pose, project, (-5, -18)):
        camera, sign, points, normal, _, offset = line
        deriv = np.median((project(plus, points, camera)-project(pose, points, camera)) @ normal)
        if abs(offset) > LOCAL_SEARCH_PX and abs(deriv) > .25:
            yaw_signs.append(np.sign(offset/deriv))
            evidence.append(line)
    views = {r[0] for r in evidence}
    sides = {r[1] for r in evidence if r[0] == 'wrist'}
    if len(views) < 2 or len(sides) != 2 or len(set(yaw_signs)) != 1:
        return []
    return evidence


def initialize_yaw(images, initial, project, pivot):
    mid = observe_band(images, initial, project, (-20,-40))
    if len({r[0] for r in mid}) < 2 or len({r[1] for r in mid}) < 2:
        raise ValueError('模块中段长边缺少多视角支持')
    def loss(degrees):
        pose = yaw_pose(initial, pivot, degrees)
        err = [np.median((project(pose, p, cam) - measured) @ normal) for cam, _, p, normal, measured, _ in mid]
        return np.mean(np.sqrt(1. + np.square(err)) - 1.)
    fit = minimize_scalar(loss, bounds=(-8., 8.), method='bounded')
    if not fit.success or abs(fit.x) >= .98*8.:
        raise ValueError('模块长边偏航初值达到搜索边界')
    return yaw_pose(initial, pivot, fit.x), float(fit.x)


def front_errors(evidence, pose, project):
    result = {}
    for cam, sign, points, _, measured, _ in evidence:
        predicted = project(pose, points, cam)
        t = predicted[-1] - predicted[0]
        normal = np.array([-t[1],t[0]]) / np.linalg.norm(t)
        result[f'{cam}/{sign}'] = float(np.mean(abs((measured-predicted[0]) @ normal)))
    return result


def _ransac_linear_inliers(z_vals, offsets, weights, tol):
    """Fit offset(z) = a + b*z robustly via vectorized deterministic pair-RANSAC + weighted refit."""
    n = len(z_vals)
    if n < 5:
        return np.zeros(n, dtype=bool), 0.0, 0.0
    z_norm = (z_vals - z_vals.mean()) / max(float(z_vals.std()), 1e-6)
    ii, jj = np.triu_indices(n, k=2)
    dz = z_norm[jj] - z_norm[ii]
    keep = np.abs(dz) >= 0.4
    ii, jj, dz = ii[keep], jj[keep], dz[keep]
    if len(ii) == 0:
        return np.zeros(n, dtype=bool), 0.0, 0.0
    bs = (offsets[jj] - offsets[ii]) / dz
    keep_b = np.abs(bs) <= 4.5
    ii, bs = ii[keep_b], bs[keep_b]
    if len(ii) == 0:
        return np.zeros(n, dtype=bool), 0.0, 0.0
    as_ = offsets[ii] - bs * z_norm[ii]
    err = np.abs(offsets[None, :] - (as_[:, None] + bs[:, None] * z_norm[None, :]))
    inlier_mat = err <= tol
    scores = np.sum(np.where(inlier_mat, weights[None, :] * (1.0 - 0.5 * (err / tol) ** 2), 0.0), axis=1)
    best_idx = int(np.argmax(scores))
    a, b = float(as_[best_idx]), float(bs[best_idx])
    inliers = inlier_mat[best_idx]
    if inliers.sum() < 5:
        return np.zeros(n, dtype=bool), a, b
    w_in = weights[inliers]
    design = np.column_stack([np.ones(int(inliers.sum())), z_norm[inliers]])
    coef = np.linalg.lstsq(design * w_in[:, None], offsets[inliers] * w_in, rcond=None)[0]
    a, b = float(coef[0]), float(coef[1])
    inliers = np.abs(offsets - (a + b * z_norm)) <= tol
    return inliers, a, b


def extract_wrist_outer_side(gray, uv, mid_uv, z_vals, search_radius, *, line_tol=1.25):
    """Extract metal outer border in wrist view, robust to internal grooves AND bright white backdrops.

    Physical photometric signatures of the silver QSFP28 shell outer border:
    1. Darker exterior (or dark contact seam before white): bright-metal-to-darker falling drop.
    2. Brighter white exterior (white table / white 3D-printed fixture brighter than matte silver metal):
       sharp matte-metal-to-bright-white rising step (both on smooth mid sides and on the post-groove front lip).
    An internal dark groove drops sharply then rebounds back to a silver metal lip (NOT blinding white exterior)
    and is skipped at most once before locking onto the outer lip.
    Linear RANSAC inlier selection along z handles large initial yaw errors cleanly.
    """
    tvec = uv[-1] - uv[0]
    length = float(np.linalg.norm(tvec))
    if length < 4.0:
        return None
    normal = np.array([-tvec[1], tvec[0]], dtype=np.float64) / length
    if normal @ (uv.mean(0) - mid_uv.mean(0)) < 0:
        normal = -normal

    step = 0.25
    pad = 5.5
    dists = np.arange(-(search_radius + pad), search_radius + pad + 1e-6, step)
    samples = uv[:, None, :] + dists[None, :, None] * normal
    h, w = gray.shape
    if np.any(samples < 0) or np.any(samples >= [w - 1, h - 1]):
        return None
    vals = cv2.remap(
        gray.astype(np.float32, copy=False),
        samples[:, :, 0].astype(np.float32),
        samples[:, :, 1].astype(np.float32),
        cv2.INTER_LINEAR,
    )
    half_k = 3  # 1.5 px transition span
    drop = vals[:, :-2 * half_k] - vals[:, 2 * half_k:]
    rise = -drop
    d_drop = dists[half_k:-half_k]
    in_window = np.abs(d_drop) <= search_radius

    n_rows = len(uv)
    rows_info = []
    groove_offs = []
    # Estimate interior metal brightness per row from the inner half of the profile
    inner_mask = (dists >= -(search_radius + 3.5)) & (dists <= min(2.0, search_radius))

    def _subpix(sig, p):
        y0, y1, y2 = float(sig[p - 1]), float(sig[p]), float(sig[p + 1])
        denom = y0 - 2.0 * y1 + y2
        sub = float(np.clip(0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0, -0.5, 0.5))
        return float(d_drop[p] + sub * step)

    for r in range(n_rows):
        row_drop = drop[r]
        row_rise = rise[r]
        row_val = vals[r]
        metal_ref = float(np.percentile(row_val[inner_mask], 85)) if inner_mask.any() else float(np.percentile(row_val, 85))
        d_peaks = np.flatnonzero(
            (row_drop[1:-1] >= row_drop[:-2])
            & (row_drop[1:-1] > row_drop[2:])
            & (row_drop[1:-1] >= 12.0)
        ) + 1
        d_peaks = [int(p) for p in d_peaks if in_window[p]]

        # Events: (off, strength, kind, is_dark_ext, is_rebound, enters_white_bg)
        # kind: 'D' (falling drop), 'R_TOP' (matte metal -> bright white backdrop), 'R_LIP' (post-groove lip -> white)
        events = []
        for p in d_peaks:
            v_idx = p + half_k
            # Measure metal lip brightness right inside the drop [d - 2.5, d - 0.25] so narrow outer lips
            # (outside an internal dark groove) are NOT dragged down by the groove 3 px inward!
            lip_lo = max(0, v_idx - 10)
            lip_hi = max(lip_lo + 1, v_idx - 1)
            in_lo = max(0, v_idx - 16)
            in_hi = max(in_lo + 1, v_idx - 4)
            tr_lo = min(len(row_val) - 1, v_idx + 2)
            tr_hi = min(len(row_val), v_idx + 9)
            ex_lo = min(len(row_val) - 1, v_idx + 6)
            ex_hi = min(len(row_val), v_idx + 19)
            if ex_hi <= ex_lo or tr_hi <= tr_lo:
                continue
            lip_bright = float(np.percentile(row_val[lip_lo:lip_hi], 85))
            in_p75 = float(np.percentile(row_val[in_lo:in_hi], 75))
            in_level = max(lip_bright, in_p75)
            if lip_bright < metal_ref - 58.0:
                continue  # interior is already dark/gray exterior, not bright metal!
            trough = float(np.min(row_val[tr_lo:tr_hi]))
            ex_med = float(np.median(row_val[ex_lo:ex_hi]))
            ex_max = float(np.max(row_val[ex_lo:ex_hi]))
            rebounds_to_bright = (ex_max - trough) >= 34.0 and ex_max >= (in_level - 62.0)
            # If the drop immediately rebounds into blinding white exterior (> in_level + 24 & >= 225),
            # it is a dark border seam entering a bright white table, NOT an internal metal groove!
            enters_white_bg = rebounds_to_bright and ex_max >= max(225.0, in_level + 24.0)
            net_dark_exterior = (in_level - ex_med) >= 12.0 and not rebounds_to_bright
            seam_before_white = (
                (in_level - trough) >= 12.0
                and (ex_max - trough) >= 6.0
                and ex_max >= (in_level - 30.0)
            )
            if not (net_dark_exterior or seam_before_white or rebounds_to_bright):
                continue
            events.append((_subpix(row_drop, p), float(row_drop[p]), 'D', net_dark_exterior, rebounds_to_bright, enters_white_bg, seam_before_white))

        # Rising outer-border candidates (matte silver metal -> brighter white table / white fixture)
        r_peaks = np.flatnonzero(
            (row_rise[1:-1] >= row_rise[:-2])
            & (row_rise[1:-1] > row_rise[2:])
            & (row_rise[1:-1] >= 15.0)
        ) + 1
        r_peaks = [int(p) for p in r_peaks if in_window[p]]

        for p in r_peaks:
            v_idx = p + half_k
            # Measure interior metal strictly inside the candidate edge [d - 5.0 .. d - 0.5 px]
            # so bright white exterior right outside d=0 never contaminates the interior metal reference.
            body_lo = max(0, v_idx - 20)
            body_hi = max(body_lo + 1, v_idx - 2)
            near_in_lo = max(0, v_idx - 6)
            near_in_hi = max(near_in_lo + 1, v_idx - 1)
            # Near exterior [d + 0.75 .. d + 2.25 px]: handles even narrow bright white strips before dark gripper.
            ex_lo = min(len(row_val) - 1, v_idx + 3)
            ex_hi = min(len(row_val), v_idx + 10)
            if ex_hi <= ex_lo:
                continue
            body_p85 = float(np.percentile(row_val[body_lo:body_hi], 85))
            near_in_med = float(np.median(row_val[near_in_lo:near_in_hi]))
            ex_med = float(np.median(row_val[ex_lo:ex_hi]))
            ex_min = float(np.min(row_val[ex_lo:ex_hi]))
            off_r = _subpix(row_rise, p)

            # A rising wall <= 2.55 px after a falling drop is the far side of that dark seam/trough,
            # NOT a separate outer metal lip.
            if any(ev[2] == 'D' and 0.25 <= (off_r - ev[0]) <= 2.55 for ev in events):
                continue

            # R_TOP: Smooth matte metal transitioning sharply up into a bright white backdrop
            # (exposure-invariant relative contrast: >= +32 above interior metal body_p85).
            # Cleanly handles both bright auto-exposure (190 -> 245) and dark far-left exposure (140 -> 202),
            # while rejecting interior metallic specular highlights (+15..+22).
            if (
                float(row_rise[p]) >= 22.0
                and near_in_med >= body_p85 - 35.0
                and ex_med >= max(165.0, body_p85 + 32.0)
                and (ex_med - near_in_med) >= 30.0
                and ex_min >= near_in_med + 16.0
            ):
                events.append((off_r, float(row_rise[p]), 'R_TOP', False, False, True, False))
            # R_LIP: Post-groove matte outer lip stepping up into bright white backdrop (exposure-invariant).
            # Only accepted when immediately following a detected rebounded internal dark groove.
            elif (
                near_in_med >= max(100.0, metal_ref - 65.0)
                and ex_med >= max(160.0, near_in_med + 15.0)
                and (ex_med - near_in_med) >= 15.0
                and ex_min >= near_in_med + 6.0
            ):
                events.append((off_r, float(row_rise[p]), 'R_LIP', False, False, True, False))

        if not events:
            continue
        events.sort(key=lambda e: e[0])

        # Walk outward from inside the metal body:
        # 1. Stop immediately on dark exterior, non-rebounding white seam, white-table border seam, or R_TOP white edge.
        # 2. Skip AT MOST ONE internal dark groove when a real outer metal lip (Type-D or Type-R) follows outside it.
        chosen = None
        skipped_groove = False
        row_grooves = []
        for idx_p, ev in enumerate(events):
            off_i, str_i, kind_i, is_dark_ext, is_rebound, enters_white, is_seam = ev
            if kind_i == 'R_LIP':
                if skipped_groove:
                    chosen = (off_i, str_i, False, False, skipped_groove)
                    break
                continue
            if kind_i == 'R_TOP':
                chosen = (off_i, str_i, False, False, skipped_groove)
                break
            # kind_i == 'D'
            if is_dark_ext or (not is_rebound) or enters_white:
                chosen = (off_i, str_i, is_dark_ext, is_rebound and not enters_white, skipped_groove)
                break
            if not skipped_groove:
                next_lip = [
                    q for q in events[idx_p + 1:]
                    if (
                        (q[2] == 'D' and 1.5 <= (q[0] - off_i) <= 6.5 and q[1] >= max(12.0, 0.14 * str_i))
                        or (q[2] in ('R_TOP', 'R_LIP') and 2.6 <= (q[0] - off_i) <= 5.2 and q[1] >= max(15.0, 0.15 * str_i))
                    )
                ]
                if next_lip:
                    skipped_groove = True
                    row_grooves.append(off_i)
                    continue
            if is_seam:
                chosen = (off_i, str_i, is_dark_ext, is_rebound, skipped_groove)
                break
        if chosen is None:
            continue
        if skipped_groove and row_grooves:
            groove_offs.append(row_grooves[-1])
        rows_info.append((r, z_vals[r], *chosen))

    # When >=25% of rows explicitly skipped an internal dark groove to reach the outer lip,
    # discard rows whose shadowed/bright-backed outer lip had no falling drop and thus stalled
    # on that same internal groove band (prevents high-contrast grooves from outvoting the true lip).
    if len(groove_offs) >= max(4, n_rows // 4):
        med_groove = float(np.median(groove_offs))
        rows_info = [
            x for x in rows_info
            if not (x[5] and not x[6] and abs(x[2] - med_groove) <= 2.25)
        ]

    min_inliers = max(6, n_rows // 3)
    if len(rows_info) < min_inliers:
        return None
    cand_row = [x[0] for x in rows_info]
    cand_z = np.asarray([x[1] for x in rows_info], dtype=np.float64)
    cand_off = np.asarray([x[2] for x in rows_info], dtype=np.float64)
    cand_w = np.asarray([min(x[3], 80.0) for x in rows_info], dtype=np.float64)
    inliers, _, _ = _ransac_linear_inliers(cand_z, cand_off, cand_w, tol=line_tol)
    if int(inliers.sum()) < min_inliers:
        return None

    mask = np.zeros(n_rows, dtype=bool)
    signed_offs = np.zeros(n_rows, dtype=np.float64)
    for k, r in enumerate(cand_row):
        if inliers[k]:
            mask[r] = True
            signed_offs[r] = cand_off[k]
    edge_px = uv + signed_offs[:, None] * normal
    return mask, edge_px, normal, signed_offs


def extract_head_metal_side(gray, uv, mid_uv, z_vals, search_radius, *, line_tol=1.25):
    """Extract metal outer border in head stereo views via tangent-smoothed outward-drop linear RANSAC."""
    tvec = uv[-1] - uv[0]
    length = float(np.linalg.norm(tvec))
    if length < 4.0:
        return None
    normal = np.array([-tvec[1], tvec[0]], dtype=np.float64) / length
    if normal @ (uv.mean(0) - mid_uv.mean(0)) < 0:
        normal = -normal

    step = 0.25
    pad = 2.5
    dists = np.arange(-(search_radius + pad), search_radius + pad + 1e-6, step)
    samples = uv[:, None, :] + dists[None, :, None] * normal
    h, w = gray.shape
    if np.any(samples < 0) or np.any(samples >= [w - 1, h - 1]):
        return None
    vals = cv2.remap(
        gray.astype(np.float32, copy=False),
        samples[:, :, 0].astype(np.float32),
        samples[:, :, 1].astype(np.float32),
        cv2.INTER_LINEAR,
    )
    vals_smooth = cv2.GaussianBlur(vals, (3, 3), 0.7)
    half_k = 3
    drop = vals_smooth[:, :-2 * half_k] - vals_smooth[:, 2 * half_k:]
    d_drop = dists[half_k:-half_k]
    in_window = np.abs(d_drop) <= search_radius

    n_rows = len(uv)
    cand_row, cand_z, cand_off, cand_w = [], [], [], []
    for r in range(n_rows):
        row_drop = drop[r]
        peaks = np.flatnonzero(
            (row_drop[1:-1] >= row_drop[:-2])
            & (row_drop[1:-1] > row_drop[2:])
            & (row_drop[1:-1] >= 3.2)
        ) + 1
        peaks = [int(p) for p in peaks if in_window[p]]
        if not peaks:
            continue
        peaks.sort(key=lambda p: row_drop[p], reverse=True)
        for p in peaks[:2]:
            if row_drop[p] < 0.55 * row_drop[peaks[0]]:
                continue
            y0, y1, y2 = float(row_drop[p - 1]), float(row_drop[p]), float(row_drop[p + 1])
            denom = y0 - 2.0 * y1 + y2
            sub = float(np.clip(0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0, -0.5, 0.5))
            off = float(d_drop[p] + sub * step)
            cand_row.append(r)
            cand_z.append(z_vals[r])
            cand_off.append(off)
            cand_w.append(min(float(row_drop[p]), 35.0))

    min_inliers = max(6, n_rows // 3)
    if len(cand_row) < min_inliers:
        return None
    cand_z = np.asarray(cand_z, dtype=np.float64)
    cand_off = np.asarray(cand_off, dtype=np.float64)
    cand_w = np.asarray(cand_w, dtype=np.float64)
    inliers, _, _ = _ransac_linear_inliers(cand_z, cand_off, cand_w, tol=line_tol)
    if int(inliers.sum()) < min_inliers:
        return None

    best_per_row = {}
    for k, r in enumerate(cand_row):
        if not inliers[k]:
            continue
        if r not in best_per_row or cand_w[k] > best_per_row[r][1]:
            best_per_row[r] = (cand_off[k], cand_w[k])
    if len(best_per_row) < min_inliers:
        return None

    mask = np.zeros(n_rows, dtype=bool)
    signed_offs = np.zeros(n_rows, dtype=np.float64)
    for r, (off, _) in best_per_row.items():
        mask[r] = True
        signed_offs[r] = off
    edge_px = uv + signed_offs[:, None] * normal
    return mask, edge_px, normal, signed_offs


def audit_wrist_outer_sides(gray_wrist, pose, project_geom, *, search_radius=8.0, line_tol=1.25):
    """Independently measure signed horizontal misalignment (px) of both wrist metal borders."""
    audit = {}
    for band_name, z_bounds in (('front', (-6.0, -18.0)), ('mid', (-18.0, -38.0))):
        z_b = np.linspace(*z_bounds, 16)
        for sign in (-1, 1):
            pts_g = np.column_stack((np.full_like(z_b, sign * 9.1), np.full_like(z_b, 4.75), z_b)) * 0.001
            mid_g = pts_g.copy()
            mid_g[:, 0] = 0.0
            uv = project_geom(pose, pts_g, 'wrist')
            mid_uv = project_geom(pose, mid_g, 'wrist')
            res = extract_wrist_outer_side(gray_wrist, uv, mid_uv, z_b, search_radius, line_tol=line_tol)
            if res is not None:
                mask, _, normal, offs = res
                audit[f'{band_name}/{sign}'] = float(np.median(offs[mask]) * normal[0])
    return audit
