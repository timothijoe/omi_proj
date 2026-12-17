"""Crop geometry/color contracts and frozen three-view replay regression."""
import json
import shutil

import numpy as np
import pytest

from attention_insertion.vision.three_camera import FROZEN_PROFILE, ThreeCameraProjector, square_crop


def test_rgb_crop_and_pixel_center_transform():
    im=np.zeros((8,8,3),np.uint8)
    im[:,:,0]=10;im[:,:,1]=30;im[:,:,2]=240
    original=im.copy()
    rgb,record=square_crop(im,[[2,2],[5,5]],size=8,padding=0)
    assert np.array_equal(im,original)
    assert np.array_equal(rgb[0,0],[240,30,10])
    assert record['box_xyxy']==[2,2,6,6]
    T=np.array(record['T_input_from_image'])
    assert T@np.array([2,2,1])==pytest.approx([.5,.5,1])
    assert np.linalg.inv(T)@np.array([6.5,6.5,1])==pytest.approx([5,5,1])


def test_crop_boundary_padding_preserves_coordinates():
    im=np.full((6,6,3),255,np.uint8)
    rgb,record=square_crop(im,[[-1,-1],[2,2]],size=4,padding=0)
    assert record['valid_fraction']==pytest.approx(9/16)
    assert not rgb[0].any() and not rgb[:,0].any()
    assert rgb[1:,1:].min()==255
    with pytest.raises(ValueError,match='outside'):
        square_crop(im,[[20,20],[25,25]])
    with pytest.raises(ValueError,match='finite'):
        square_crop(im,[[np.nan,1]])


def test_optional_crop_shift_uses_real_pixels_and_updates_pixel_transform():
    im=np.arange(8*8*3,dtype=np.uint8).reshape(8,8,3)
    rgb,record=square_crop(im,[[0,0],[2,2]],size=5,padding=1,shift_inside=True)
    assert record['box_xyxy']==[0,0,5,5] and record['valid_fraction']==1
    np.testing.assert_array_equal(rgb,im[:5,:5,::-1])
    np.testing.assert_array_equal(record['T_input_from_image'],np.eye(3))


@pytest.fixture
def projector():
    if not FROZEN_PROFILE.exists():
        pytest.skip('local three-camera experiment profile is not installed')
    return ThreeCameraProjector(FROZEN_PROFILE)


def test_three_view_regression_and_clean_inputs(projector):
    # Independently saved position03 review projection, before this API was introduced.
    q=[95.12290817256,-98.9185812378,-67.42245040888,-86.9679400635,3.93088265428,-7.47056221014,18.28848781588]
    marker=next(p for name,p,_ in projector.paths if name=='marker')[[3,0,1,2]]
    uv=projector.project(marker,q)
    expected={
        'wrist':[[939.232592457387,751.6810174695491],[981.8158141035615,751.5078844583854],[982.6808857817146,771.1483264513107],[937.2398529500741,771.3130474950599]],
        'left':[[975.1976064055386,506.8629938494947],[1016.1945126619541,504.54463771181514],[1014.1630625699447,531.3885355748228],[972.6824820006689,533.6687040894168]],
        'right':[[727.8764495613402,506.8629938494947],[768.2761305661099,504.54463771181514],[763.2578768820681,531.3885355748228],[722.3882875590002,533.6687040894168]],
    }
    for name in expected:np.testing.assert_allclose(uv[name],expected[name],atol=1e-7,rtol=0)
    images={n:np.full((h,w,3),[12,23,34],np.uint8) for n,w,h in [('wrist',1920,1080),('left',1280,960),('right',1280,960)]}
    arrays,drawn,record=projector.prepare(images,q)
    for rgb in arrays.values():
        assert rgb.shape==(3,128,128,3)
        assert rgb.dtype==np.uint8
        assert np.array_equal(rgb[0,64,64],[34,23,12])
    for name in images:
        assert np.array_equal(images[name][0,0],[12,23,34])
        assert not np.array_equal(images[name],drawn[name])
    # A common head correction must never move the wrist projection.
    projector.D[:3,3]+=[.001,.002,.003]
    changed=projector.project(marker,q)
    np.testing.assert_array_equal(changed['wrist'],uv['wrist'])
    assert np.max(np.abs(changed['left']-uv['left']))>1


def test_rejects_tampered_profile_snapshot(projector,tmp_path):
    folder=FROZEN_PROFILE.parent
    shutil.copy2(FROZEN_PROFILE,tmp_path/'profile.json')
    for item in projector.profile['files'].values():shutil.copy2(folder/item['path'],tmp_path/item['path'])
    with (tmp_path/'contact_frame.json').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='hash mismatch'):
        ThreeCameraProjector(tmp_path/'profile.json')


def test_profile_crop_margin_preserves_projection_but_expands_input_context(projector,tmp_path):
    # A crop margin is versioned in the profile; it must not move calibration.
    document=json.loads(FROZEN_PROFILE.read_text())
    for item in document['files'].values():
        item['path']=str((FROZEN_PROFILE.parent/item['path']).resolve())
    document['crop_padding_px']=36
    path=tmp_path/'profile.json';path.write_text(json.dumps(document))
    expanded=ThreeCameraProjector(path)
    q=[95.1229,-98.9186,-67.4225,-86.9679,3.9309,-7.4706,18.2885]
    images={n:np.zeros((h,w,3),np.uint8) for n,w,h in [('wrist',1920,1080),('left',1280,960),('right',1280,960)]}
    _,_,old=projector.prepare(images,q);_,_,new=expanded.prepare(images,q)
    for name in ['wrist','left','right']:
        np.testing.assert_array_equal(projector.project(projector.region_points,q)[name],expanded.project(expanded.region_points,q)[name])
        a=old['crops']['insertion'][name]['box_xyxy'];b=new['crops']['insertion'][name]['box_xyxy']
        assert b==[a[0]-24,a[1]-24,a[2]+24,a[3]+24]
    document['crop_padding_px']=True;path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='crop padding'):ThreeCameraProjector(path)


def test_checks_tcp_for_both_capture_sources(projector):
    from attention_insertion.tools.three_camera import check_tcp
    check_tcp(projector,{'tcp':projector.contact['tcp']})
    check_tcp(projector,{'source':'sdk04_readonly','controller_tool':{'tool_kine':projector.contact['tcp']['tool_xyzabc']}})
    with pytest.raises(ValueError,match='TCP differs'):
        check_tcp(projector,{'tcp':{'calib_mode':'measure','tool_xyzabc':[0]*6}})
    with pytest.raises(ValueError,match='TCP differs'):
        check_tcp(projector,{})
