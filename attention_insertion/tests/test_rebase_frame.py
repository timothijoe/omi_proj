"""Origin changes preserve the object but change wrench moment/action pivot."""
import hashlib,json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from attention_insertion.annotation.rebase_frame import rebase_profile
from attention_insertion.vision.three_camera import ThreeCameraProjector,REFINED_PROFILE,DEFAULT_PROFILE
from attention_insertion.geometry.frame_transforms import tcp_base_wrench_to_a,tcp_base_twist_to_a

@pytest.fixture
def pair(tmp_path):
    if not REFINED_PROFILE.exists():pytest.skip('local calibrated profile unavailable')
    definition='front_metal_upper_midpoint_v1';offset=np.array([0,.00475,0])
    target=rebase_profile(REFINED_PROFILE,tmp_path/'upper_A',offset,frame_id=definition,description='frontmost metal upper-edge midpoint')
    return ThreeCameraProjector(REFINED_PROFILE),ThreeCameraProjector(target),offset


def test_origin_is_front_upper_edge_midpoint_and_all_physical_projections_preserved(pair):
    old,new,offset=pair
    top=[p[0] for n,p,_ in new.paths if n in ('main_1','main_-1')]
    np.testing.assert_allclose(np.mean(top,axis=0),np.zeros(3),atol=1e-15)
    for q in ([55.9687,-59.1117,-16.0478,-85.6104,-42.5685,-15.7412,51.6969],
              [95.1229,-98.9186,-67.4225,-86.9679,3.9309,-7.4706,18.2885]):
        for (name,p,_),(name2,p2,_) in zip(old.paths,new.paths):
            assert name==name2
            np.testing.assert_allclose(p2,p-offset,atol=1e-15)
            a,b=old.project(p,q),new.project(p2,q)
            for camera in a:np.testing.assert_allclose(a[camera],b[camera],atol=1e-9,rtol=0)
        a,b=old.project(old.region_points,q),new.project(new.region_points,q)
        for camera in a:np.testing.assert_allclose(a[camera],b[camera],atol=1e-9,rtol=0)


def test_overlay_cross_and_axes_do_not_enter_policy_rgb(pair):
    old,new,_=pair;q=[55.9687,-59.1117,-16.0478,-85.6104,-42.5685,-15.7412,51.6969]
    images={n:np.full((h,w,3),[20,45,70],np.uint8) for n,w,h in [('wrist',1920,1080),('left',1280,960),('right',1280,960)]}
    arrays,drawn,meta=new.prepare(images,q);previous,_,_=old.prepare(images,q)
    points=new.project([[0,0,0]],q)
    for camera in points:
        np.testing.assert_allclose(meta['a_origin_px'][camera],points[camera][0],atol=1e-10)
        assert not np.array_equal(images[camera],drawn[camera])
        assert np.all(images[camera]==[20,45,70])
    for key in arrays:np.testing.assert_array_equal(arrays[key],previous[key])
    assert meta['a_frame']['id']=='front_metal_upper_midpoint_v1'


def test_wrench_moment_and_twist_change_consistently_at_new_origin(pair):
    old,new,offset=pair;q=[55.9687,-59.1117,-16.0478,-85.6104,-42.5685,-15.7412,51.6969];BE=old.arm.tcp(q)
    w=np.array([7,-2,11,.1,-.2,.3]);v=np.array([.01,-.02,.03,.4,-.5,.6])
    wa=tcp_base_wrench_to_a(w,BE,old.T_E_A);wb=tcp_base_wrench_to_a(w,BE,new.T_E_A)
    va=tcp_base_twist_to_a(v,BE,old.T_E_A);vb=tcp_base_twist_to_a(v,BE,new.T_E_A)
    np.testing.assert_allclose(wb[:3],wa[:3],atol=1e-12)
    np.testing.assert_allclose(wb[3:],wa[3:]-np.cross(offset,wa[:3]),atol=1e-12)
    np.testing.assert_allclose(vb[:3],va[:3]+np.cross(va[3:],offset),atol=1e-12)
    assert wb@vb==pytest.approx(wa@va,abs=1e-12)


def test_rebase_never_overwrites_source_or_existing_profile(tmp_path,pair):
    before=hashlib.sha256(REFINED_PROFILE.read_bytes()).hexdigest();old,new,offset=pair
    with pytest.raises(FileExistsError):rebase_profile(REFINED_PROFILE,new.profile_path.parent,offset,frame_id='x',description='x')
    assert hashlib.sha256(REFINED_PROFILE.read_bytes()).hexdigest()==before


def test_learning_contract_cannot_mix_two_a_origins():
    from omi_hil_rl.a_insertion.config import Config
    from omi_hil_rl.a_insertion.streams import Assembler
    cfg=Config()
    assert cfg.fingerprint!=replace(cfg,a_frame_definition='legacy_insertion_center_v1').fingerprint
    if not REFINED_PROFILE.exists():pytest.skip('local calibrated profile unavailable')
    with pytest.raises(ValueError,match='A origin definition differs'):Assembler(cfg,REFINED_PROFILE)
