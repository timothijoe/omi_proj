import cv2
import numpy as np
import pytest

from attention_insertion.annotation.printed_regrasp import exact_dictionary, PrintedRegraspEstimator

def test_all_rotations_and_labels_require_unique_upright_id4():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for ident in range(50):
        render=getattr(cv2.aruco,'generateImageMarker',None) or cv2.aruco.drawMarker
        grid=render(dictionary,ident,60)[5::10,5::10]
        for turns in range(4):
            if ident == 4 and turns == 0:
                assert exact_dictionary(grid)==255
            else:
                with pytest.raises(ValueError):
                    exact_dictionary(np.rot90(grid,turns))

def test_burst_rejects_moving_joints_and_repeated_frames_before_decoding():
    estimator=object.__new__(PrintedRegraspEstimator)
    rows=[dict(q_deg=[0]*7,head_ns=i+1,wrist_ns=i+1) for i in range(8)]
    rows[3]['q_deg']=[1]*7
    with pytest.raises(ValueError,match='moved'):
        estimator.prepare_burst(rows,[0]*7,np.eye(4))
    rows[3]=dict(rows[2])
    with pytest.raises(ValueError,match='sequence'):
        estimator.prepare_burst(rows,[0]*7,np.eye(4))


def test_long_side_yaw_needs_two_views_and_improves_unused_front_band():
    from attention_insertion.annotation.module_side_check import (
        discrepant_front, initialize_yaw, front_errors, yaw_pose, LOCAL_SEARCH_PX)
    pivot=np.array([0.,0.,-.061])
    seed=np.eye(4)
    cameras={'wrist':(3000.,2500.),'left':(2400.,1800.),'right':(2550.,1900.)}
    def project(t,p,cam):
        xyz=p@t[:3,:3].T+t[:3,3]
        sx,sz=cameras[cam]
        return np.column_stack((120+sx*xyz[:,0],45-sz*xyz[:,2]))
    def scene(angle):
        target=yaw_pose(seed,pivot,angle)
        body=np.array([[-9.1,4.75,0],[9.1,4.75,0],[9.1,4.75,-51],[-9.1,4.75,-51]])*.001
        images={}
        for name in cameras:
            im=np.full((240,240,3),35,np.uint8)
            cv2.fillConvexPoly(im,np.rint(project(target,body,name)*16).astype('int32'),
                               (200,200,200),lineType=cv2.LINE_AA,shift=4)
            images[name]=im
        return images
    normal=scene(0)
    assert not discrepant_front(normal,seed,project,pivot)
    from attention_insertion.annotation.module_side_check import moderate_front
    for angle in (-1., 1.):
        shifted = scene(angle)
        # Each side is displaced by less than the old four-pixel search radius.
        assert not discrepant_front(shifted,seed,project,pivot)
        checks = moderate_front(shifted,seed,project,pivot)
        assert {c[0] for c in checks} == set(cameras)
        assert not moderate_front(dict(normal,wrist=shifted['wrist']),seed,project,pivot)
    assert not moderate_front(normal,seed,project,pivot)
    tilted=scene(5)
    assert not discrepant_front(dict(normal,wrist=tilted['wrist']),seed,project,pivot)
    observations=discrepant_front(tilted,seed,project,pivot)
    assert {row[0] for row in observations}==set(cameras)
    corrected,angle=initialize_yaw(tilted,seed,project,pivot)
    assert angle==pytest.approx(5,abs=.6)
    assert max(front_errors(observations,corrected,project).values())<LOCAL_SEARCH_PX
    with pytest.raises(ValueError):
        initialize_yaw({k:np.zeros_like(v) for k,v in tilted.items()},seed,project,pivot)


def test_wrist_silhouettes_follow_outer_metal_border_past_dark_streak():
    from attention_insertion.annotation.module_side_check import wrist_silhouettes

    def project(pose, points, camera):
        return np.column_stack((100+2000*points[:,0], 30-2000*points[:,2]))

    image = np.full((140,200,3),90,np.uint8)
    image[25:130,85:122] = 215
    image[25:130,114:117] = 15
    sides = wrist_silhouettes(image,np.eye(4),project,(-6.,-17.))
    assert len(sides)==2
    for _, _, _, normal, _, offset in sides:
        assert offset*normal[0] == pytest.approx(3.,abs=1.)


def test_forward_decode_200_accepts_only_upright_id4_under_blur_and_gradient():
    from attention_insertion.annotation.printed_regrasp import forward_decode_dictionary
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    render = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
    # Head-camera realistic size: 42 x 24 px with anisotropic blur & illumination gradient
    quad = np.array([[20., 44.], [20., 20.], [62., 20.], [62., 44.]], dtype=np.float64)  # BL, TL, TR, BR
    dst = np.float32([[20., 20.], [62., 20.], [62., 44.], [20., 44.]])
    src = np.float32([[0., 0.], [60., 0.], [60., 60.], [0., 60.]])
    H = cv2.getPerspectiveTransform(src, dst)
    yy, xx = np.mgrid[:68, :84].astype(np.float32)
    grad = 0.25 * (xx - 42.0) - 0.35 * (yy - 32.0)

    def synth(grid60):
        canvas = np.full((68, 84), 175.0, dtype=np.float32)
        warped = cv2.warpPerspective(grid60.astype(np.float32), H, (84, 68), flags=cv2.INTER_AREA, borderValue=175.0)
        mask = cv2.warpPerspective(np.full((60, 60), 255, np.uint8), H, (84, 68)) > 0
        canvas[mask] = 45.0 + 0.55 * warped[mask]
        blurred = cv2.GaussianBlur(canvas, (0, 0), sigmaX=1.3, sigmaY=1.7) + grad
        img = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # 1. Upright ID=4 must pass with strong margin even under heavy vertical blur and lighting gradient
    id4 = render(dictionary, 4, 60)
    refined, info = forward_decode_dictionary(synth(id4), quad)
    assert refined.shape == (4, 2) and np.max(np.linalg.norm(refined - quad, axis=1)) < 1.5
    assert info['decode_r2'] > 0.70 and info['decode_rms_ratio'] > 1.15 and info['decode_contrast'] > 60.0

    # 2. All 3 wrong rotations of ID=4 must be rejected
    for turns in (1, 2, 3):
        with pytest.raises(ValueError, match='no unique exact upright code'):
            forward_decode_dictionary(synth(np.rot90(id4, turns)), quad)

    # 3. Sample across all 49 wrong dictionary IDs (test every wrong ID upright, plus rotated subset)
    for ident in range(50):
        if ident == 4:
            continue
        pat = render(dictionary, ident, 60)
        with pytest.raises(ValueError, match='no unique exact upright code'):
            forward_decode_dictionary(synth(pat), quad)

    # 4. Flat image and pure random noise must be rejected
    with pytest.raises(ValueError):
        forward_decode_dictionary(np.full((68, 84, 3), 120, np.uint8), quad)
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError):
        forward_decode_dictionary(rng.integers(40, 220, size=(68, 84, 3), dtype=np.uint8), quad)


def test_extract_wrist_outer_side_skips_internal_dark_groove_and_handles_yaw():
    from attention_insertion.annotation.module_side_check import extract_wrist_outer_side
    h, w = 180, 220
    gray = np.full((h, w), 148.0, dtype=np.float32)
    # Build a tilted bright metal body whose true right edge is x(y) = 132 + 0.08*(y - 90)
    # with a deep internal dark groove 3.5 px INSIDE the right edge, followed by a bright metal lip!
    yy = np.arange(h)
    for y in range(20, 160):
        x_right = 132.0 + 0.08 * (y - 90.0)
        x_left = 72.0 + 0.08 * (y - 90.0)
        for x in range(int(x_left), int(x_right) + 1):
            gray[y, x] = 212.0
        # Deep narrow internal groove 3.5 px inside right edge (drops to 125 then rebounds to 198 lip!)
        g_center = int(round(x_right - 3.5))
        gray[y, g_center - 1:g_center + 1] = 126.0
        gray[y, g_center + 1:int(x_right) + 1] = 196.0
    gray = cv2.GaussianBlur(gray, (0, 0), 0.6)

    # Give an initially skewed prediction (vertical at x=128, ~4 px off with slope error!)
    z_vals = np.linspace(-6.0, -44.0, 26)
    ys = np.linspace(30.0, 150.0, 26)
    uv_pred = np.column_stack([np.full_like(ys, 128.0), ys])
    mid_pred = np.column_stack([np.full_like(ys, 100.0), ys])

    res = extract_wrist_outer_side(gray, uv_pred, mid_pred, z_vals, search_radius=9.0, line_tol=1.25)
    assert res is not None
    mask, edge_px, normal, _ = res
    assert mask.sum() >= 20
    assert normal[0] > 0.99
    true_x = 132.0 + 0.08 * (ys[mask] - 90.0)
    err = np.abs(edge_px[mask, 0] - true_x)
    assert float(np.median(err)) < 0.75
    assert float(np.max(err)) < 1.25


def test_extract_wrist_outer_side_handles_specular_glare_and_matte_outer_lip():
    from attention_insertion.annotation.module_side_check import extract_wrist_outer_side
    h, w = 140, 180
    # Reproduces field capture 0a99f6df front/-1: specular metal glare (218), dark internal groove (112) at -3.75 px,
    # matte silver outer lip (168) before bright white-gray background (150) with seam trough (142).
    gray = np.full((h, w), 150.0, dtype=np.float32)
    for y in range(20, 120):
        x_right = 110
        gray[y, 60:x_right + 1] = 218.0
        gray[y, x_right - 4:x_right - 2] = 112.0
        gray[y, x_right - 2:x_right + 1] = 168.0
        gray[y, x_right + 1:x_right + 3] = 142.0
    gray = cv2.GaussianBlur(gray, (0, 0), 0.5)

    z_vals = np.linspace(-6.0, -18.0, 16)
    ys = np.linspace(30.0, 110.0, 16)
    uv_pred = np.column_stack([np.full_like(ys, 110.0), ys])
    mid_pred = np.column_stack([np.full_like(ys, 80.0), ys])

    res = extract_wrist_outer_side(gray, uv_pred, mid_pred, z_vals, search_radius=8.0, line_tol=1.25)
    assert res is not None
    mask, edge_px, normal, _ = res
    assert mask.sum() >= 10 and normal[0] > 0.99
    err = np.abs(edge_px[mask, 0] - 110.0)
    assert float(np.median(err)) < 0.75


def test_extract_wrist_outer_side_ignores_groove_when_front_lip_is_shadowed_against_bright_backdrop():
    from attention_insertion.annotation.module_side_check import extract_wrist_outer_side
    h, w = 140, 180
    # Reproduces low-start capture 4ec198b1 front/-1:
    # - Bright white fixture backdrop (190) outside right edge x=110.
    # - Top 7 rows: metal outer lip (x=108..110) falls in fixture shadow (120 < backdrop 190 -> rising edge, no drop),
    #   leaving only the high-contrast internal dark groove at x=106 (175 -> 90 -> 190).
    # - Bottom 9 rows: metal outer lip is lit (218 -> 182), skipping the groove at x=106 and landing cleanly on x=110.
    gray = np.full((h, w), 190.0, dtype=np.float32)
    x_right = 110
    for y in range(20, 120):
        if y < 65:
            gray[y, 60:x_right - 3] = 175.0
            gray[y, x_right - 3:x_right - 1] = 90.0
            gray[y, x_right - 1:x_right + 1] = 115.0
        else:
            gray[y, 60:x_right - 3] = 185.0
            gray[y, x_right - 3:x_right - 1] = 100.0
            gray[y, x_right - 1:x_right + 1] = 218.0
            gray[y, x_right + 1:x_right + 4] = 180.0
    gray = cv2.GaussianBlur(gray, (0, 0), 0.5)

    z_vals = np.linspace(-6.0, -18.0, 16)
    ys = np.linspace(30.0, 110.0, 16)
    uv_pred = np.column_stack([np.full_like(ys, float(x_right)), ys])
    mid_pred = np.column_stack([np.full_like(ys, 80.0), ys])

    # True pose: must pick true outer edge at x=110 (not internal groove at x=106.5)
    res = extract_wrist_outer_side(gray, uv_pred, mid_pred, z_vals, search_radius=8.0, line_tol=1.25)
    assert res is not None
    mask, edge_px, normal, offs = res
    assert mask.sum() >= 7 and normal[0] > 0.99
    assert abs(float(np.median(offs[mask]))) < 0.75
    assert abs(float(np.median(edge_px[mask, 0])) - x_right) < 0.75

    # Perturbed pose (+3.5 px misaligned): must still faithfully report ~-3.5 px misalignment
    uv_bad = uv_pred.copy()
    uv_bad[:, 0] += 3.5
    res_bad = extract_wrist_outer_side(gray, uv_bad, mid_pred, z_vals, search_radius=8.0, line_tol=1.25)
    assert res_bad is not None
    mask_b, _, _, offs_b = res_bad
    assert abs(float(np.median(offs_b[mask_b])) - (-3.5)) < 0.75


def test_extract_wrist_outer_side_handles_bright_white_backdrop_rising_edges_and_rejects_misaligned():
    from attention_insertion.annotation.module_side_check import extract_wrist_outer_side
    h, w = 140, 180
    x_right = 110
    z_vals = np.linspace(-18.0, -38.0, 16)
    ys = np.linspace(30.0, 110.0, 16)
    uv_true = np.column_stack([np.full_like(ys, float(x_right)), ys])
    mid_pred = np.column_stack([np.full_like(ys, 80.0), ys])

    # Case 1: Smooth silver metal (~190) against narrow bright white table strip (248, 3.5px wide) then dark gripper (105).
    # Must lock onto x_right=110 (rising edge), NOT walk across the white strip to the dark gripper at x=114!
    gray_mid = np.full((h, w), 105.0, dtype=np.float32)
    gray_mid[20:120, 60:x_right + 1] = 190.0
    gray_mid[20:120, x_right + 1:x_right + 5] = 248.0
    gray_mid = cv2.GaussianBlur(gray_mid, (0, 0), 0.5)

    res = extract_wrist_outer_side(gray_mid, uv_true, mid_pred, z_vals, search_radius=8.0, line_tol=1.25)
    assert res is not None
    mask, edge_px, normal, offs = res
    assert mask.sum() >= 12 and normal[0] > 0.99
    assert abs(float(np.median(offs[mask]))) < 0.85

    # Perturbed pose (+3.5 px off) on the bright white backdrop must still faithfully report ~-3.5 px misalignment
    uv_bad = uv_true.copy()
    uv_bad[:, 0] += 3.5
    res_bad = extract_wrist_outer_side(gray_mid, uv_bad, mid_pred, z_vals, search_radius=8.0, line_tol=1.25)
    assert res_bad is not None
    mask_b, _, _, offs_b = res_bad
    assert abs(float(np.median(offs_b[mask_b])) - (-3.5)) < 0.85

    # Case 2: Front side with internal dark groove (125 at -3.5px), matte outer lip (175), then bright white backdrop (220).
    # Must skip the groove and lock onto the rising outer lip at x=110 (not stall at -3.5px groove!).
    gray_front = np.full((h, w), 220.0, dtype=np.float32)
    gray_front[20:120, 60:x_right - 4] = 212.0
    gray_front[20:120, x_right - 4:x_right - 2] = 125.0
    gray_front[20:120, x_right - 2:x_right + 1] = 175.0
    gray_front = cv2.GaussianBlur(gray_front, (0, 0), 0.5)

    z_front = np.linspace(-6.0, -18.0, 16)
    res_f = extract_wrist_outer_side(gray_front, uv_true, mid_pred, z_front, search_radius=8.0, line_tol=1.25)
    assert res_f is not None
    mask_f, _, _, offs_f = res_f
    assert mask_f.sum() >= 12
    assert abs(float(np.median(offs_f[mask_f]))) < 0.85

    # Case 3: Specular outer lip (240) dropping into white table seam (195 -> 240) with distant dark floor (95) 6px out.
    # Must skip internal groove AT MOST ONCE and stop at x=110 (never double-skip to x=116!).
    gray_dbl = np.full((h, w), 95.0, dtype=np.float32)
    gray_dbl[20:120, 60:x_right - 4] = 225.0
    gray_dbl[20:120, x_right - 4:x_right - 2] = 135.0
    gray_dbl[20:120, x_right - 2:x_right + 1] = 240.0
    gray_dbl[20:120, x_right + 1:x_right + 2] = 195.0
    gray_dbl[20:120, x_right + 2:x_right + 7] = 242.0
    gray_dbl = cv2.GaussianBlur(gray_dbl, (0, 0), 0.5)

    res_d = extract_wrist_outer_side(gray_dbl, uv_true, mid_pred, z_front, search_radius=8.0, line_tol=1.25)
    assert res_d is not None
    mask_d, _, _, offs_d = res_d
    assert mask_d.sum() >= 12
    assert abs(float(np.median(offs_d[mask_d]))) < 0.85

    # Case 4: Dark auto-exposure far-left capture (matte metal ~140 -> white fixture ~202, +62 contrast < 225).
    # Must remain exposure-invariant and lock onto x_right=110 while still rejecting +3.5px perturbed poses.
    gray_dark = np.full((h, w), 202.0, dtype=np.float32)
    gray_dark[20:120, 60:x_right + 1] = 140.0
    gray_dark = cv2.GaussianBlur(gray_dark, (0, 0), 0.5)
    res_dk = extract_wrist_outer_side(gray_dark, uv_true, mid_pred, z_vals, search_radius=8.0, line_tol=1.25)
    assert res_dk is not None
    mask_dk, _, _, offs_dk = res_dk
    assert mask_dk.sum() >= 12 and abs(float(np.median(offs_dk[mask_dk]))) < 0.85
    res_dk_bad = extract_wrist_outer_side(gray_dark, uv_bad, mid_pred, z_vals, search_radius=8.0, line_tol=1.25)
    assert res_dk_bad is not None
    mask_dkb, _, _, offs_dkb = res_dk_bad
    assert abs(float(np.median(offs_dkb[mask_dkb])) - (-3.5)) < 0.85


def test_marker_seed_9dof_decouples_legal_head_fk_and_rejects_excessive_drift():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation

    est = object.__new__(PrintedRegraspEstimator)
    est.marker = np.array([
        [-0.005, 0.00475, -0.056],
        [-0.005, 0.00475, -0.066],
        [ 0.005, 0.00475, -0.066],
        [ 0.005, 0.00475, -0.056],
    ], dtype=np.float64)
    est.proj = SimpleNamespace(T_A_geometry=np.eye(4))

    # Oblique wrist camera + front stereo cameras (reproduces ~2.5x ray-leverage when head drifts ~3mm)
    def project(T, p, cam, dt_head_b=None):
        xyz = p @ T[:3, :3].T + T[:3, 3]
        if cam == 'wrist':
            # Oblique view looking down-forward along Z with strong depth coupling
            depth = np.maximum(0.05, 0.14 + 0.85 * xyz[:, 2] + 0.50 * xyz[:, 1])
            return np.column_stack([960.0 + 1100.0 * xyz[:, 0] / depth, 740.0 - 1100.0 * (xyz[:, 1] - 0.35 * xyz[:, 2]) / depth])
        pts_b = xyz + (dt_head_b if dt_head_b is not None else 0.0)
        b_off = -0.04 if cam == 'left' else 0.04
        depth = np.maximum(0.20, 0.45 + pts_b[:, 2])
        return np.column_stack([640.0 + 1400.0 * (pts_b[:, 0] + b_off) / depth, 360.0 - 1400.0 * pts_b[:, 1] / depth])

    T_true = np.eye(4)
    T_true[:3, :3] = Rotation.from_rotvec(np.deg2rad([1.5, -2.0, 1.0])).as_matrix()
    T_true[:3, 3] = np.array([0.059, -0.0036, 0.011])

    # 1. Legal 3.2 mm head FK drift: triangulated seed starts shifted by +dt_true; 9-DoF cleanly recovers both!
    dt_legal = np.array([-0.0012, -0.0028, -0.0010])
    observed_ok = {c: project(T_true, est.marker, c, dt_legal) for c in ('wrist', 'left', 'right')}
    T_tri = np.eye(4)
    T_tri[:3, 3] = T_true[:3, 3] + dt_legal
    T_seed, dt_seed = est._marker_seed_9dof(T_tri, observed_ok, project, sigma_fk_mm=1.8, max_fk_mm=4.5)
    assert np.linalg.norm((T_seed[:3, 3] - T_true[:3, 3]) * 1000.0) < 0.8
    assert np.linalg.norm((dt_seed - dt_legal) * 1000.0) < 0.8

    # 2. Excessive 6.5 mm head FK drift (> 4.5 mm bound): MUST strictly reject!
    dt_bad = np.array([0.0, -0.0065, 0.0])
    observed_bad = {c: project(T_true, est.marker, c, dt_bad) for c in ('wrist', 'left', 'right')}
    T_tri_bad = np.eye(4)
    T_tri_bad[:3, 3] = T_true[:3, 3] + dt_bad
    with pytest.raises(ValueError, match='boundary'):
        est._marker_seed_9dof(T_tri_bad, observed_bad, project, sigma_fk_mm=1.8, max_fk_mm=4.5)


def test_three_camera_projector_head_fk_residual_non_accumulating_and_wrist_invariant():
    from attention_insertion.vision.three_camera import ThreeCameraProjector

    proj = object.__new__(ThreeCameraProjector)
    proj.D_base = np.eye(4, dtype=float)
    proj.D_base[:3, 3] = [0.004, -0.001, 0.001]
    proj.D = proj.D_base.copy()
    proj.head_fk_residual_mm = None

    # Apply first residual: D shifts by exact residual in meters
    proj.set_head_fk_residual_mm([-1.5, -2.5, -1.0])
    assert np.allclose(proj.D[:3, :3], np.eye(3))
    assert np.allclose(proj.D[:3, 3], [0.0025, -0.0035, 0.0])
    assert proj.head_fk_residual_mm == [-1.5, -2.5, -1.0]

    # Re-applying the same residual must NOT double-accumulate!
    proj.set_head_fk_residual_mm([-1.5, -2.5, -1.0])
    assert np.allclose(proj.D[:3, 3], [0.0025, -0.0035, 0.0])

    # Resetting to None restores exact D_base
    proj.set_head_fk_residual_mm(None)
    assert np.allclose(proj.D, proj.D_base)
    assert proj.head_fk_residual_mm is None

    # Non-finite values must raise ValueError without mutating D_base
    with pytest.raises(ValueError, match='finite'):
        proj.set_head_fk_residual_mm([1.0, float('nan'), 0.0])
    assert np.allclose(proj.D, proj.D_base)
