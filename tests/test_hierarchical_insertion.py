"""Isolation, causality and direct action contracts for the opt-in hierarchy."""
import copy
import hashlib
import json
import numpy as np
import pytest
from omi_hil_rl.training.hierarchical_insertion.reference import (
    ReferenceConfig,ReferenceProvider,pose,exp_rotation,log_rotation,socket_pose)
from omi_hil_rl.training.hierarchical_insertion.environment import HierarchicalEnv
from omi_hil_rl.training.hierarchical_insertion.system1 import decode_pose,pose_label


def manifest():
    return dict(socket_to_world=dict(position_m=[0.,0.,0.],rotation=np.eye(3).tolist()),
        preinsert_tcp_position=[0.,0.,-.005],seated_tcp_position=[0.,0.,.05],goal_tcp_rotation=np.eye(3).tolist())


def info(z=-.01):
    return dict(tcp_position=[0.,0.,z],tcp_rotation=np.eye(3).tolist(),contact_force_mean_N=0.,
        insertion_depth_mm=z*1000,is_success=False,teacher_requests=0)


def images():return {k:np.zeros((10,3,128,128),np.uint8) for k in ('rgb','wrist_rgb')}


def test_zero_noise_equivalence_and_episode_repeatability():
    a=ReferenceProvider(manifest());b=ReferenceProvider(manifest(),ReferenceConfig(mode='noisy'))
    for provider in (a,b):provider.reset(1);provider.observe(0,images(),info())
    np.testing.assert_array_equal(a.features(pose([0,0,-.01],np.eye(3)),0),b.features(pose([0,0,-.01],np.eye(3)),0))
    c=ReferenceProvider(manifest(),ReferenceConfig(mode='noisy',episode_bias_mm=1,translation_noise_mm=.1))
    c.reset(8);c.observe(0,images(),info());before=c.active['entry'].copy()
    c.reset(8);c.observe(0,images(),info());np.testing.assert_array_equal(before,c.active['entry'])
    assert not np.allclose(before,a.active['entry'])


def test_learned_predictor_receives_no_truth_and_delayed_pose_uses_capture_frame():
    def predict(obs,current):
        assert set(obs)=={'rgb','wrist_rgb'}
        return current@pose([0,0,.01],np.eye(3))
    provider=ReferenceProvider(manifest(),ReferenceConfig(mode='learned',delay_steps=2,update_steps=5),predict)
    provider.reset(1);provider.observe(0,images(),info(-.01));assert provider.active is None
    poisoned=info(.03);poisoned['socket_to_world']='must never be read'
    provider.observe(2,images(),poisoned)
    np.testing.assert_allclose(provider.active['entry'][:3,3],[0,0,-.005])
    assert provider.audit(2)['age_steps']==2


def test_path_tracks_global_frame_change_and_rotations_roundtrip():
    m=manifest();provider=ReferenceProvider(m);provider.reset(1);provider.observe(0,images(),info())
    now=pose([0,0,-.01],np.eye(3));expected=provider.features(now,0)
    change=pose([.3,.2,.1],exp_rotation([.2,.1,-.4]));new=copy.deepcopy(m)
    for key in ('preinsert_tcp_position','seated_tcp_position'):new[key]=(change[:3,:3]@np.array(m[key])+change[:3,3]).tolist()
    new['goal_tcp_rotation']=change[:3,:3].tolist();new['socket_to_world']=dict(position_m=change[:3,3].tolist(),rotation=change[:3,:3].tolist())
    other=ReferenceProvider(new);other.reset(1)
    moved=change@now;state=info();state.update(tcp_position=moved[:3,3],tcp_rotation=moved[:3,:3])
    other.observe(0,images(),state)
    np.testing.assert_allclose(expected,other.features(moved,0),atol=1e-5)
    for v in ([.1,.2,.3],[0,0,np.pi],[0,0,0]):np.testing.assert_allclose(exp_rotation(log_rotation(exp_rotation(v))),exp_rotation(v),atol=1e-6)
    np.testing.assert_allclose(decode_pose(pose_label(now,change)),np.linalg.inv(now)@change,atol=1e-6)


def test_socket_relocation_consistent_without_reset_only_field():
    m=manifest();i=info();i['socket_pose']=dict(dx_mm=1.,dy_mm=-2.,yaw_deg=.5)
    estimated=socket_pose(i,m)
    i['socket_to_world']=dict(position_m=estimated[:3,3],rotation=estimated[:3,:3])
    np.testing.assert_allclose(socket_pose(i,m),estimated)


class Client:
    def __init__(self,digest):self.metadata=dict(transfer_sha256=digest,execution_config={'max_steps':10});self.calls=[]
    def reset(self,seed,**kwargs):self.state=info();return images(),copy.deepcopy(self.state)
    def step(self,a):
        self.calls.append(a.copy());self.state['tcp_position'][2]+=float(a[2])*.001
        self.state.update(executed_action=a.tolist(),insertion_depth_mm=self.state['tcp_position'][2]*1000)
        return images(),.25,False,False,copy.deepcopy(self.state)
    def close(self):pass
    def teacher(self):raise AssertionError('no implicit teacher allowed')


def test_env_passes_backward_action_and_reward_unchanged_no_teacher(tmp_path):
    p=tmp_path/'transfer.json';p.write_text(json.dumps({'manifest':manifest()}));digest=hashlib.sha256(p.read_bytes()).hexdigest()
    c=Client(digest);env=HierarchicalEnv(c,tmp_path,ReferenceConfig(mode='noisy',episode_bias_mm=1.))
    obs,_=env.reset(seed=7);assert env.observation_space.contains(obs)
    a=np.array([0,0,-.8,0,0,0],np.float32)
    nxt,r,term,trunc,detail=env.step(a)
    assert r==.25 and not term and not trunc
    np.testing.assert_array_equal(c.calls[0],a)
    assert nxt['history'].reshape(4,19)[-1,2]<0
    assert detail['system1']['retreat_owner']=='system0'
    assert not nxt['history'].reshape(4,19)[:,-7:].any()
    with pytest.raises(ValueError):env.step(np.ones(7,np.float32))
    env.close()


def test_noisy_reference_does_not_expose_clean_goal_through_observation(tmp_path):
    p=tmp_path/'transfer.json';p.write_text(json.dumps({'manifest':manifest()}));digest=hashlib.sha256(p.read_bytes()).hexdigest()
    env=HierarchicalEnv(Client(digest),tmp_path,ReferenceConfig(mode='noisy',episode_bias_mm=2.))
    obs,_=env.reset(seed=4)
    current=env.current.copy();env.info['task_goal_position']=[999,999,999];env.info['lateral_error_mm']=999
    for key,value in obs.items():np.testing.assert_array_equal(value,env._observation()[key])
    assert set(obs)=={'reference','history'}
    env.close()


def test_invalid_configs_rejected():
    with pytest.raises(ValueError):ReferenceConfig(mode='gt',translation_noise_mm=.1)
    with pytest.raises(ValueError):ReferenceConfig(delay_steps=-1)
    with pytest.raises(ValueError):ReferenceConfig(spacing_mm=float('nan'))
    with pytest.raises(ValueError):decode_pose(np.zeros(9))


def test_saved_visual_predictor_rejects_assets_and_does_not_use_task_truth(tmp_path):
    import torch
    from omi_hil_rl.training.hierarchical_insertion.system1 import PoseNetwork,VisualPredictor,S1_VERSION
    model=PoseNetwork()
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        model.target_mean.copy_(torch.tensor([0.,0.,.2,1.,0.,0.,0.,1.,0.]))
    checkpoint=tmp_path/'s1.pt'
    torch.save(dict(version=S1_VERSION,model=model.state_dict(),transfer_sha256='asset',training_seeds=[1],validation_seeds=[2]),checkpoint)
    with pytest.raises(ValueError):VisualPredictor(checkpoint,'other')
    predictor=VisualPredictor(checkpoint,'asset')
    result=predictor(images(),pose([.1,.2,.3],np.eye(3)))
    np.testing.assert_allclose(result[:3,3],[.1,.2,.5],atol=1e-7)
    assert predictor.used_seeds==[1,2]


def test_training_and_evaluation_checkpoint_schemas_are_isolated(tmp_path):
    from omi_hil_rl.training.hierarchical_insertion.cli import load_metadata
    file=tmp_path/'system0.zip';file.write_bytes(b'old format')
    file.with_suffix('.json').write_text(json.dumps({'model_sha256':'wrong'}))
    with pytest.raises(ValueError,match='changed'):load_metadata(file)


def test_progress_can_decrease_when_system0_retreats():
    provider=ReferenceProvider(manifest());provider.reset(1);provider.observe(0,images(),info())
    far=provider.features(pose([0,0,.02],np.eye(3)),1)
    back=provider.features(pose([0,0,.01],np.eye(3)),2)
    assert back[-3]<far[-3]


def test_explicit_vecenv_seed_advances_following_automatic_resets(tmp_path):
    p=tmp_path/'transfer.json';p.write_text(json.dumps({'manifest':manifest()}));digest=hashlib.sha256(p.read_bytes()).hexdigest()
    env=HierarchicalEnv(Client(digest),tmp_path,seed_start=100)
    env.reset(seed=150);assert env.seed_used==150
    env.reset();assert env.seed_used==151
    env.reset();assert env.seed_used==152
    env.close()
