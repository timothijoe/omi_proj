"""Local captured-image regression: no robot, camera, receiver or training."""
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from unittest.mock import Mock
from scipy.spatial.transform import Rotation
from attention_insertion.annotation.regrasp import RegraspEstimator
from attention_insertion.vision.three_camera import REPO, DEFAULT_PROFILE

ROOT=REPO/'local/a_insertion/regrasp_checks_20261111'
FLAT=ROOT/'home_marker_flat_20261111_152040'
FILES={'wrist':'wrist_undistorted.png','left':'head_left_rect.png','right':'head_right_rect.png'}

def test_appearance_fallback_keeps_primary_success_and_geometry_rejection():
    est=object.__new__(RegraspEstimator);est.appearance_reference={'path':'primary'}
    est.appearance_fallback=Mock()
    for result in ({'quality_passed':True}, {'quality_passed':False,'reason':'geometry'}):
        est._estimate_single=Mock(return_value=result)
        assert est.estimate({},[],None) is result
    est.appearance_fallback._estimate_single.assert_not_called()

@pytest.mark.parametrize('reason',['wrist: weak marker match 0.6',
    'wrist: nonstraight or ambiguous marker border 1: 1.4px','left: insufficient black border 1'])
def test_appearance_fallback_does_not_retry_other_failures(reason):
    est=object.__new__(RegraspEstimator);est.appearance_reference={};est.appearance_fallback=Mock()
    est._estimate_single=Mock(side_effect=ValueError(reason))
    with pytest.raises(ValueError,match=reason):est.estimate({},[],None)
    est.appearance_fallback._estimate_single.assert_not_called()

@pytest.mark.parametrize('passed',[False,True])
def test_appearance_fallback_preserves_second_full_quality_result(passed):
    est=object.__new__(RegraspEstimator);est.appearance_reference={'path':'primary'}
    est._estimate_single=Mock(side_effect=ValueError('wrist: insufficient black border 1'))
    est.appearance_fallback=Mock();est.appearance_fallback._estimate_single.return_value={'quality_passed':passed}
    images={};q=[];prior=np.eye(4);result=est.estimate(images,q,prior)
    assert result['quality_passed'] is passed
    assert result['appearance_fallback_attempt']['accepted'] is passed
    est.appearance_fallback._estimate_single.assert_called_once_with(images,q,prior)

def test_appearance_fallback_propagates_second_border_failure():
    est=object.__new__(RegraspEstimator);est.appearance_reference={};est.appearance_fallback=Mock()
    est._estimate_single=Mock(side_effect=ValueError('wrist: insufficient black border 1'))
    est.appearance_fallback._estimate_single.side_effect=ValueError('wrist: nonstraight border')
    with pytest.raises(ValueError,match='fallback: wrist: nonstraight border'):est.estimate({},[],None)


@pytest.mark.parametrize('passed',[False,True])
def test_perspective_option_preserves_existing_fit_result(passed):
    est=object.__new__(RegraspEstimator);est.wrist_perspective_initialization=True
    result={'quality_passed':passed};est._estimate_affine_references=Mock(return_value=result)
    est._estimate_single=Mock()
    assert est.estimate({},[],None) is result
    est._estimate_single.assert_not_called()


@pytest.mark.parametrize('passed',[False,True])
def test_perspective_retry_keeps_full_geometry_result(passed):
    est=object.__new__(RegraspEstimator);est.wrist_perspective_initialization=True
    est._estimate_affine_references=Mock(side_effect=ValueError('wrist: nonstraight or ambiguous marker border 0: 0.93px'))
    est._estimate_single=Mock(return_value={'quality_passed':passed})
    images={};q=[];prior=np.eye(4);result=est.estimate(images,q,prior)
    assert result['quality_passed'] is passed and result['wrist_perspective_attempt']['accepted'] is passed
    est._estimate_single.assert_called_once_with(images,q,prior,wrist_perspective=True)


def test_perspective_does_not_retry_weak_appearance():
    est=object.__new__(RegraspEstimator);est.wrist_perspective_initialization=True
    est._estimate_affine_references=Mock(side_effect=ValueError('wrist: weak marker match 0.6'))
    est._estimate_single=Mock()
    with pytest.raises(ValueError,match='weak marker'):est.estimate({},[],None)
    est._estimate_single.assert_not_called()


@pytest.mark.parametrize('job,passed',[
    ('e9524f07e8144cdab939623529f8e1bd',True),
    ('ff23b4a0952a434f9dcfb459f019bcc9',True),
    ('3b5c48940c3845279f0de305ee30d1c2',False),
])
def test_opt_in_perspective_on_recorded_tilt_and_faded_border(job,passed,tmp_path):
    root=REPO/'local/a_insertion/rl_visual_bc_20261117_01/calibration'/job
    source=REPO/'local/insertion_v2/marker_appearance_20261117_01/manifest.json'
    if not (root/'request.json').exists() or not source.exists():pytest.skip('local recorded tilt captures required')
    doc=json.loads(source.read_text());doc['wrist_perspective_initialization']=True
    ref=tmp_path/'reference.json';ref.write_text(json.dumps(doc))
    request=json.loads((root/'request.json').read_text());est=RegraspEstimator(request['profile'],appearance_reference=ref)
    images={n:cv2.imread(f) for n,f in request['images'].items()}
    try:result=est.estimate(images,request['q_deg'],request['T_E_A'])
    except ValueError:
        assert not passed;return
    assert result['quality_passed'] is passed
    if passed:
        assert result['marker_observation_mode']['wrist']=='physical-black-border'
        for view,mode in result['marker_observation_mode'].items():
            if mode=='physical-black-border':
                assert max(v for k,v in result['marker_edge_straightness_px'].items() if k.startswith(view+'/'))<=.8
        assert result['marker_rms_px']['wrist']<1.7 and max(result['body_rms_px'].values())<2
        assert not result['geometry_or_head_mapping_refitted']


@pytest.mark.parametrize('kind',['lifted','stereo_shift'])
def test_opt_in_perspective_still_rejects_bad_physical_cases(kind,tmp_path):
    source=REPO/'local/insertion_v2/marker_appearance_20261117_01/manifest.json'
    if not source.exists() or not (FLAT/'capture.json').exists():pytest.skip('local reference captures required')
    doc=json.loads(source.read_text());doc['wrist_perspective_initialization']=True
    ref=tmp_path/'reference.json';ref.write_text(json.dumps(doc))
    est=RegraspEstimator(TODAY_PROFILE,appearance_reference=ref)
    images,q=capture(ROOT/'home_20261111_151309' if kind=='lifted' else FLAT)
    if kind=='stereo_shift':images['left']=cv2.warpAffine(images['left'],np.float32([[1,0,14],[0,1,0]]),(1280,960))
    try:result=est.estimate(images,q,est.proj.T_E_A.copy())
    except (ValueError,cv2.error):return
    assert not result['quality_passed']

@pytest.fixture
def estimator():
    if not DEFAULT_PROFILE.exists() or not (FLAT/'capture.json').exists():
        pytest.skip('local calibrated profile and recorded Home images required')
    return RegraspEstimator()

def capture(path,index=0):
    c=json.loads((path/'capture.json').read_text());pair=c['pairs'][index]
    p=REPO/pair['directory'];images={n:cv2.imread(str(p/f)) for n,f in FILES.items()}
    return images,pair.get('joints',{}).get('q_deg',c['q_deg'])

@pytest.mark.parametrize('pattern',['position_01_*','position_02_*','position_03_*'])
def test_accepted_three_poses_still_estimable(estimator,pattern):
    paths=list((REPO/'local/insertion_v2/validation_20261110').glob(pattern))
    if not paths:pytest.skip('local accepted reference capture missing')
    images,q=capture(paths[0]);result=estimator.estimate(images,q,estimator.proj.T_E_A.copy())
    assert result['quality_passed'],result['reason']
    assert not result['geometry_or_head_mapping_refitted']


def test_regrasp_static_repeats_one_shared_pose_without_mutating_fixed_mapping(estimator):
    prior=estimator.proj.T_E_A.copy();D=estimator.proj.D.copy();M=estimator.proj.T_A_M.copy();results=[]
    for i in range(3):
        images,q=capture(FLAT,i);r=estimator.estimate(images,q,prior)
        assert r['quality_passed'],r['reason'];results.append(r)
    reference=np.array(results[0]['T_E_A'])
    for r in results[1:]:
        T=np.array(r['T_E_A'])
        assert np.linalg.norm(T[:3,3]-reference[:3,3])<.0005
        assert Rotation.from_matrix(reference[:3,:3].T@T[:3,:3]).magnitude()<np.radians(.6)
    np.testing.assert_array_equal(estimator.proj.D,D)
    np.testing.assert_array_equal(estimator.proj.T_A_M,M)
    assert max(results[0]['body_rms_px'].values())<2
    assert results[0]['review_warnings']  # Do not conceal the held-out tail error.


def test_pre_glue_lifted_marker_rejected(estimator):
    images,q=capture(ROOT/'home_20261111_151309')
    with pytest.raises(ValueError,match='weak marker match'):
        estimator.estimate(images,q,estimator.proj.T_E_A.copy())


def test_inconsistent_stereo_image_cannot_pass_single_shared_pose(estimator):
    images,q=capture(FLAT)
    # Artificial one-camera pixel shift; cannot repair it by changing D or shape.
    images['left']=cv2.warpAffine(images['left'],np.float32([[1,0,14],[0,1,0]]),(1280,960))
    try:r=estimator.estimate(images,q,estimator.proj.T_E_A.copy())
    except (ValueError,cv2.error):return
    assert not r['quality_passed']


@pytest.mark.parametrize('job',[
    '0fbf7f7e64ae402c97b1ded00eee3ca0',
    'bb85f973eb05460ca608d65076353df4',
])
def test_recorded_wrist_aspect_change_keeps_physical_quality_gates(job):
    root=REPO/'local/a_insertion/demos_20261113_01/calibration'/job
    if not (root/'request.json').exists():pytest.skip('local recorded aspect-change capture required')
    request=json.loads((root/'request.json').read_text())
    est=RegraspEstimator(request['profile'])
    images={n:cv2.imread(str(root/(n+'.png'))) for n in ['wrist','left','right']}
    r=est.estimate(images,request['q_deg'],request['T_E_A'])
    assert r['quality_passed'],r['reason']
    assert r['confidence']['wrist']['ncc']>=.8
    sx,sy=r['confidence']['wrist']['initial_scale_xy']
    assert abs(sx-sy)>.05
    assert max(r['marker_edge_straightness_px'].values())<=.8
    assert not r['geometry_or_head_mapping_refitted']


def test_recorded_ambiguous_border_still_rejected_after_aspect_search():
    root=REPO/'local/a_insertion/demos_20261113_01/calibration/44da6dae96e74c6fa544cef21f321865'
    if not (root/'request.json').exists():pytest.skip('local ambiguous-border capture required')
    request=json.loads((root/'request.json').read_text())
    images={n:cv2.imread(str(root/(n+'.png'))) for n in ['wrist','left','right']}
    with pytest.raises(ValueError,match='nonstraight or ambiguous marker border'):
        RegraspEstimator(request['profile']).estimate(images,request['q_deg'],request['T_E_A'])


APPEARANCE=REPO/'local/insertion_v2/marker_appearance_20261113_01/manifest.json'
TODAY_PROFILE=REPO/'local/insertion_v2/projection_20261112/crop_padding36_inside/profile.json'

@pytest.fixture
def stained_reference():
    if not APPEARANCE.exists():pytest.skip('local reviewed stained-marker appearance required')
    return APPEARANCE


@pytest.mark.parametrize('relative',[
    'demos_20261113_01/calibration/0fbf7f7e64ae402c97b1ded00eee3ca0',
    'demos_20261113_01/calibration/bb85f973eb05460ca608d65076353df4',
    'demos_20261113_01/calibration/44da6dae96e74c6fa544cef21f321865',
    'validation_20261113/static_calibration_live_01/calibration/c6e954c4d6cc44ed9c0f23a66392eadb',
])
def test_stained_reference_passes_separate_flat_captures_with_original_geometry_gates(stained_reference,relative):
    root=REPO/'local/a_insertion'/relative
    if not (root/'request.json').exists():pytest.skip('local holdout image capture required')
    request=json.loads((root/'request.json').read_text())
    est=RegraspEstimator(request['profile'],appearance_reference=stained_reference)
    fixed=[est.proj.D.copy(),est.proj.T_A_M.copy()]
    r=est.estimate({n:cv2.imread(f) for n,f in request['images'].items()},request['q_deg'],request['T_E_A'])
    assert r['quality_passed'],r['reason']
    assert max(r['marker_edge_straightness_px'].values())<=.8
    assert r['marker_rms_px']['wrist']<1.7 and max(r['body_rms_px'].values())<2
    assert r['appearance_reference']['views']==['wrist']
    np.testing.assert_array_equal(est.proj.D,fixed[0]);np.testing.assert_array_equal(est.proj.T_A_M,fixed[1])


def test_stained_reference_still_rejects_actual_lifted_marker(stained_reference):
    est=RegraspEstimator(TODAY_PROFILE,appearance_reference=stained_reference)
    images,q=capture(ROOT/'home_20261111_151309')
    with pytest.raises(ValueError):est.estimate(images,q,est.proj.T_E_A.copy())


def test_stained_reference_cannot_repair_inconsistent_stereo(stained_reference):
    est=RegraspEstimator(TODAY_PROFILE,appearance_reference=stained_reference)
    images,q=capture(FLAT)
    images['left']=cv2.warpAffine(images['left'],np.float32([[1,0,14],[0,1,0]]),(1280,960))
    try:r=est.estimate(images,q,est.proj.T_E_A.copy())
    except (ValueError,cv2.error):return
    assert not r['quality_passed']


def test_stained_reference_rejects_changed_source_evidence(stained_reference,tmp_path):
    document=json.loads(stained_reference.read_text())
    result=tmp_path/'changed_result.json';result.write_text(Path(document['source_result']['path']).read_text()+' ')
    document['source_result']['path']=str(result)
    manifest=tmp_path/'reference.json';manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='source hash mismatch'):
        RegraspEstimator(TODAY_PROFILE,appearance_reference=manifest)


def test_fallback_reference_requires_matching_hash(stained_reference,tmp_path):
    document=json.loads(stained_reference.read_text())
    document['calibration_fallback']={'path':str(stained_reference),'sha256':'0'*64}
    path=tmp_path/'reference.json';path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='source hash mismatch'):
        RegraspEstimator(TODAY_PROFILE,appearance_reference=path)


def test_fallback_reference_cannot_chain(stained_reference,tmp_path):
    import hashlib
    document=json.loads(stained_reference.read_text())
    document['calibration_fallback']={'path':str(stained_reference),
        'sha256':hashlib.sha256(stained_reference.read_bytes()).hexdigest()}
    nested=tmp_path/'nested.json';nested.write_text(json.dumps(document))
    document['calibration_fallback']={'path':str(nested),
        'sha256':hashlib.sha256(nested.read_bytes()).hexdigest()}
    path=tmp_path/'reference.json';path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='nested calibration fallback'):
        RegraspEstimator(TODAY_PROFILE,appearance_reference=path)


def test_stained_reference_rejects_manifest_hash_or_profile_mismatch(stained_reference,tmp_path):
    with pytest.raises(ValueError,match='manifest hash mismatch'):
        RegraspEstimator(TODAY_PROFILE,appearance_reference=stained_reference,appearance_reference_sha256='0'*64)
    document=json.loads(stained_reference.read_text());document['profile_sha256']='0'*64
    manifest=tmp_path/'reference.json';manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='camera profile mismatch'):
        RegraspEstimator(TODAY_PROFILE,appearance_reference=manifest)
