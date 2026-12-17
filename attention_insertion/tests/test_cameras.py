"""Cameras in the A frame tree and per-grasp contact-frame comparison; offline."""
import copy
import json
import shutil

import numpy as np
import pytest

from attention_insertion.annotation.measure_contact_frame import compare_contact
from attention_insertion.geometry.se3 import inverse

marvin_stereo = pytest.importorskip('marvin_stereo')
from attention_insertion.geometry.cameras import (WRIST_DIR, head_stereo_pose_base,  # noqa: E402
                                                  load_wrist_camera)
from attention_insertion.geometry.corrected_fk import CorrectedArm  # noqa: E402

if not (WRIST_DIR / 'calibration.json').exists():
    pytest.skip('wrist calibration not vendored on this machine', allow_module_level=True)

TOOL = [5.0, 0.0, 200.0, -180.0, -90.0, 0.0]
Q = np.array([59.76, -91.38, -28.70, -61.24, -29.94, -15.84, 47.37])
T_E_A = np.array([[0., 0., 1., .020], [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]])


@pytest.fixture(scope='module')
def model():
    return marvin_stereo.StereoRobot()


@pytest.fixture(scope='module')
def arm(model):
    return CorrectedArm('left', TOOL, model)


def test_wrist_camera_rides_with_a(arm):
    cam = load_wrist_camera(arm)
    T_A_C = cam.pose_in_a(T_E_A)
    for dq in (np.zeros(7), np.r_[5., -3, 2, 8, -10, 6, 15]):
        q = Q + dq
        T_B_A = arm.tcp(q) @ T_E_A
        assert inverse(T_B_A) @ cam.pose_base(q) == pytest.approx(T_A_C, abs=1e-9)
    # a point 5 cm ahead of A projects to the same pixel via BASE or via A
    p_a = np.array([0., 0., .05, 1.])
    p_b = (arm.tcp(Q) @ T_E_A @ p_a)[:3]
    p_c = (inverse(T_A_C) @ p_a)[:3]
    assert cam.project_base_points(p_b, Q) == pytest.approx(cam.project(p_c), abs=1e-6)
    uv = cam.project(p_c)[0]
    assert 0 < uv[0] < cam.image_size[0] and 0 < uv[1] < cam.image_size[1]
    assert np.isnan(cam.project([[0., 0., -1.]])).all()


def test_wrist_calibration_must_share_the_fk(arm, tmp_path):
    bad = tmp_path / 'wrist'
    shutil.copytree(WRIST_DIR, bad)
    doc = json.loads((bad / 'calibration.json').read_text())
    doc['robot']['arms']['left']['corrected_mdh_mm_deg'][2][2] += 1.0     # 1 mm different link
    raw = json.dumps(doc).encode()
    (bad / 'calibration.json').write_bytes(raw)
    import hashlib
    manifest = json.loads((bad / 'manifest.json').read_text())
    manifest['sha256']['calibration.json'] = hashlib.sha256(raw).hexdigest()
    (bad / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='different corrected FK'):
        load_wrist_camera(arm, bad)
    (bad / 'calibration.json').write_bytes(raw + b' ')
    with pytest.raises(RuntimeError, match='manifest'):
        load_wrist_camera(arm, bad)
    with pytest.raises(ValueError, match='left arm'):
        load_wrist_camera(CorrectedArm('right', TOOL, arm.model))


def test_head_stereo_pose_is_rigid(model):
    T = head_stereo_pose_base(model)
    assert T[:3, :3] @ T[:3, :3].T == pytest.approx(np.eye(3), abs=1e-9)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.)


def test_compare_contact(tmp_path):
    ref = tmp_path / 'ref.json'
    from attention_insertion.annotation.contact_frame import contact_document, write_document
    write_document(ref, contact_document(T_E_A, tool_xyzabc=TOOL, calib_mode='measure', source='test', inputs={}))
    moved = copy.deepcopy(T_E_A)
    moved[:3, 3] += [.001, .002, 0.]
    c = np.cos(np.radians(3)); s = np.sin(np.radians(3))
    moved[:3, :3] = moved[:3, :3] @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    out = compare_contact(moved, ref)
    assert out['origin_shift_mm'] == pytest.approx(np.sqrt(5), abs=1e-3)
    assert out['z_axis_change_deg'] == pytest.approx(3., abs=1e-3)


def test_head_stereo_projection_inverts_predict(model):
    from attention_insertion.geometry.cameras import head_stereo_project
    r = model.predict([543.3, 217.6, 357.5, 217.6], arm='left')
    assert head_stereo_project(model, r['xyz'])[0] == pytest.approx([543.3, 217.6, 357.5, 217.6], abs=1e-6)


def test_roi_boxes_and_overlay(arm, model):
    from attention_insertion.geometry.roi import region_corners_a, roi_in_cameras
    from attention_insertion.tools.show_roi import draw
    cam = load_wrist_camera(arm)
    # insertion home (2026-11-05); the head stereo was re-aimed for it on 2026-11-06 (marvin_stereo 1.1.0)
    q = np.array([90.85, -105.40, -87.13, -85.57, 17.70, -3.79, .23])
    T_B_A = arm.tcp(q) @ T_E_A
    rois = roi_in_cameras(T_B_A, q, cam, model, region_corners_a())
    assert set(rois) == {'wrist_raw', 'head_left_rect', 'head_right_rect'}
    for r in rois.values():
        u0, v0, u1, v1 = r['box_px']
        assert u0 <= r['a_px'][0] <= u1 and v0 <= r['a_px'][1] <= v1
    # the two rectified eyes share the row of A
    assert rois['head_left_rect']['a_px'][1] == pytest.approx(rois['head_right_rect']['a_px'][1], abs=1e-6)
    bigger = roi_in_cameras(T_B_A, q, cam, None, region_corners_a(.03, .04, .08))['wrist_raw']['box_px']
    small = rois['wrist_raw']['box_px']
    assert bigger[2] - bigger[0] > small[2] - small[0]
    image = np.zeros((1080, 1920, 3), np.uint8)
    drawn = draw(image, lambda p: cam.project_base_points(p, q), T_B_A, region_corners_a())
    assert drawn.any() and not image.any()


def test_vectorized_head_projection_matches_original_pointwise_map():
    import numpy as np
    from marvin_stereo import StereoRobot
    from attention_insertion.geometry.cameras import head_stereo_project
    s=StereoRobot();M=np.asarray(s.arms['left']['observation_from_mdh_T']);rng=np.random.default_rng(3)
    corrected=np.c_[rng.uniform(-.1,.1,25),rng.uniform(-.1,.1,25),rng.uniform(-.2,.9,25)]
    points=(corrected-M[:3,3])@np.linalg.inv(M[:3,:3]).T;expected=np.full((len(points),4),np.nan)
    for i,p in enumerate(points):
        target=M[:3,:3]@p+M[:3,3];camera=target.copy()
        for _ in range(20):
            d=s.kernel_centers-camera;w=np.exp(-.5*(np.sqrt(np.einsum('ij,ij->i',d,d))/s.kernel_length)**2);camera=target-w@s.kernel_coefficients
        if camera[2]<=0:continue
        for k,P in enumerate(s.projections):
            h=np.asarray(P)@np.r_[camera,1.];expected[i,2*k:2*k+2]=h[:2]/h[2]
    np.testing.assert_allclose(head_stereo_project(s,points),expected,atol=1e-7,rtol=0,equal_nan=True)
    assert head_stereo_project(s,[]).shape==(0,4)
