"""Executed-action replay, handoff, checkpoint and evaluation isolation checks."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from omi_hil_rl.training.hierarchical_insertion.environment import HierarchicalEnv
from omi_hil_rl.training.hierarchical_insertion.reference import ReferenceConfig
from omi_hil_rl.training.hierarchical_insertion.intervention import ScriptedInterventionSAC, ScriptedReplayBuffer
from omi_hil_rl.training.hierarchical_insertion.cli import train_s0, evaluate, evaluate_rule


class Client:
    teacher_action=np.array([0,0,-.4,0,0,0],np.float32)
    def __init__(self,digest,horizon=12,timeout=False,forbid_teacher=False):
        self.horizon=horizon;self.timeout=timeout;self.forbid_teacher=forbid_teacher
        self.metadata=dict(transfer_sha256=digest,execution_config=dict(max_steps=horizon,recovery_controller={'version':'test'}))
        self.seeds=[];self.commands=[];self.teacher_total=0;self.reset_options=[]
    def reset(self,seed,**kwargs):
        self.reset_options.append(copy.deepcopy(kwargs))
        self.seed=seed;self.seeds.append(seed);self.n=0;self.queries=0
        self.state=dict(episode=len(self.seeds),tcp_position=[0.,0.,.01],tcp_rotation=np.eye(3).tolist(),contact_force_mean_N=0.,
            contact_force_N=0.,active_mean_force_limit_N=20.,insertion_depth_mm=10.,is_success=False,
            teacher_requests=0,lateral_error_mm=.01,alignment_angle_rad=.001,entry_qualified=True,
            recovery_active=False,recovery_required=False,failed=False,terminated=False,truncated=False)
        if 'socket_pose' in kwargs:self.state['socket_pose']=copy.deepcopy(kwargs['socket_pose'])
        return {},copy.deepcopy(self.state)
    def teacher(self):
        if self.forbid_teacher:raise AssertionError('evaluation attempted to query teacher')
        self.teacher_total+=1;self.queries+=1
        return self.teacher_action.copy(),{'kind':'scripted'}
    def step(self,action):
        self.n+=1;self.commands.append((self.seed,action.copy()))
        self.state['tcp_position'][2]+=float(action[2])*.001
        done=self.n==self.horizon
        self.state.update(insertion_depth_mm=self.state['tcp_position'][2]*1000,
            teacher_requests=self.queries,executed_action=action.tolist(),is_success=done and not self.timeout,
            terminated=done and not self.timeout,truncated=done and self.timeout)
        return {},.125,self.state['terminated'],self.state['truncated'],copy.deepcopy(self.state)
    def close(self):pass


def environment(tmp_path,mode='scripted',reference_input='path',target_schedule=None,reset_distribution=None,**kwargs):
    tmp_path.mkdir(parents=True,exist_ok=True)
    path=tmp_path/'transfer.json'
    path.write_text(json.dumps(dict(manifest=dict(socket_to_world=dict(position_m=[0,0,0],rotation=np.eye(3).tolist()),
        preinsert_tcp_position=[0,0,-.005],seated_tcp_position=[0,0,.05],goal_tcp_rotation=np.eye(3).tolist()))))
    client=Client(hashlib.sha256(path.read_bytes()).hexdigest(),**kwargs)
    if reset_distribution is not None:
        client.metadata['reset_capabilities']={'initial_pose':'test'}
        client.metadata['execution_config']['socket_pose_randomization']={'translation_mm':5.,'yaw_deg':0.}
    return HierarchicalEnv(client,tmp_path,ReferenceConfig(),seed_start=100,intervention=mode,trace=tmp_path/'trace.jsonl',
                           reference_input=reference_input,target_schedule=target_schedule,reset_distribution=reset_distribution)


@pytest.fixture(autouse=True)
def small_torch_threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_takeover_and_handoff_use_actual_action_in_motion_history(tmp_path):
    env=environment(tmp_path);env.reset(seed=10);proposal=np.full(6,.2,np.float32)
    for _ in range(8):
        obs,r,_,_,info=env.step(proposal)
        assert info['action_source']=='scripted_intervention' and r==.125
        np.testing.assert_array_equal(obs['history'].reshape(4,19)[-1,6:12],Client.teacher_action)
        np.testing.assert_array_equal(info['policy_action'],proposal)
    obs,_,_,_,info=env.step(proposal)
    assert info['action_source']=='policy' and info['ownership_event']=='handoff'
    assert info['intervention_stats']['handoff_events']==1
    assert env.client.teacher_total==8
    assert set(obs)=={'reference','history'}
    env.close()
    rows=[json.loads(s) for s in (tmp_path/'trace.jsonl').read_text().splitlines()][1:]
    assert rows[0]['action']!=rows[0]['policy_action'] and rows[-1]['action_source']=='policy'


@pytest.mark.parametrize('timeout',[False,True])
def test_sac_stores_executed_actions_and_terminal_observations(tmp_path,timeout):
    env=environment(tmp_path,timeout=timeout)
    model=ScriptedInterventionSAC('MultiInputPolicy',env,buffer_size=64,learning_starts=2,batch_size=4,
        policy_kwargs=dict(net_arch=[16,16]),replay_buffer_class=ScriptedReplayBuffer,
        seed=100,device='cpu')
    before=copy.deepcopy(model.actor.state_dict());model.learn(24)
    b=model.replay_buffer
    assert b.counts()==dict(total=24,scripted_intervention=16,policy=8,human=0)
    np.testing.assert_allclose(b.actions[:8,0],np.tile(Client.teacher_action,(8,1)))
    assert not np.array_equal(b.proposed_actions[:8],b.actions[:8])
    for j in [11,23]:
        assert b.dones[j,0]==1 and b.timeouts[j,0]==int(timeout)
        np.testing.assert_allclose(b.next_observations['history'][j,0].reshape(4,19)[-1,6:12],b.actions[j,0])
        assert b.next_observations['history'][j,0].any()
    assert model.intervention_bc_updates>0 and model._n_updates>0
    assert any(not torch.equal(v,model.actor.state_dict()[k]) for k,v in before.items())
    env.close()


def args(output,**kw):
    output.mkdir()
    value=dict(output=output,steps=14,bc_steps=0,model=None,demos=None,device='cpu',seed=700,
        capacity=64,learning_starts=2,batch_size=4,intervention_fraction=.5,intervention_bc_weight=1.)
    value.update(kw);return SimpleNamespace(**value)


def test_resume_preserves_rule_replay_and_evaluation_disables_teacher(tmp_path):
    env=environment(tmp_path/'env1');a=args(tmp_path/'train');train_s0(a,env);env.close()
    meta=json.loads((a.output/'system0.json').read_text());old=ScriptedInterventionSAC.load(a.output/'system0.zip')
    old.load_replay_buffer(a.output/'replay.pkl');saved=old.replay_buffer.actions[:14].copy()
    env2=environment(tmp_path/'env2');b=args(tmp_path/'resume',steps=4,model=a.output/'system0.zip')
    train_s0(b,env2)
    assert env2.client.seeds[0]>max(meta['training_seeds'])
    env2.close()
    new=ScriptedInterventionSAC.load(b.output/'system0.zip');new.load_replay_buffer(b.output/'replay.pkl')
    assert new.num_timesteps==18 and new.replay_buffer.size()==18
    np.testing.assert_array_equal(new.replay_buffer.actions[:14],saved)
    assert new.intervention_bc_updates>old.intervention_bc_updates
    assert new.replay_buffer.scripted[:14].sum()==old.replay_buffer.scripted[:14].sum()
    ev=environment(tmp_path/'evalenv',mode='none',forbid_teacher=True)
    output=tmp_path/'evaluation';output.mkdir()
    evaluate(SimpleNamespace(model=b.output/'system0.zip',seed=900,episodes=2,device='cpu',output=output),ev)
    assert ev.client.teacher_total==0
    assert all(c['teacher_requests']==0 for c in json.loads((output/'evaluation.json').read_text())['cases'])
    ev.close()
    unsafe=environment(tmp_path/'unsafe_eval')
    with pytest.raises(ValueError,match='disable intervention'):
        evaluate(SimpleNamespace(model=b.output/'system0.zip',seed=901,episodes=1,device='cpu',output=output),unsafe)
    assert unsafe.client.teacher_total==0
    unsafe.close()
    rejected=environment(tmp_path/'rejectenv',mode='none',forbid_teacher=True)
    real_step=rejected.client.step
    def reject_third(action):
        if rejected.client.n==2:raise RuntimeError('IKError: synthetic joint limit rejection before execution')
        return real_step(action)
    rejected.client.step=reject_third
    rejection_out=tmp_path/'reject_eval';rejection_out.mkdir()
    evaluate(SimpleNamespace(model=b.output/'system0.zip',seed=950,episodes=2,device='cpu',output=rejection_out),rejected)
    cases=json.loads((rejection_out/'evaluation.json').read_text())['cases']
    assert len(cases)==2 and all(c['failure']=='ik_action_rejected' and c['steps']==2 and c['attempted_steps']==3 for c in cases)
    assert len(rejected.client.commands)==4 and rejected.client.teacher_total==0
    assert len((rejection_out/'rejected_actions.jsonl').read_text().splitlines())==2
    rejected.close()


def test_seed_audit_uses_finished_transition_before_vecenv_reset(tmp_path):
    env=environment(tmp_path/'env',horizon=1);a=args(tmp_path/'train',steps=4,learning_starts=100)
    train_s0(a,env);env.close()
    assert json.loads((a.output/'system0.json').read_text())['training_seeds']==[700,701,702,703]
    report=json.loads((a.output/'training_report.json').read_text())
    assert all(r['assisted_success'] and not r['autonomous_success'] for r in report['episodes'])


def test_replay_rejects_proposal_as_executed_and_preserves_ring_provenance(tmp_path):
    env=environment(tmp_path);obs,_=env.reset(seed=9)
    replay=ScriptedReplayBuffer(2,env.observation_space,env.action_space,device='cpu')
    batched={k:v[None] for k,v in obs.items()};zero=np.zeros((1,6),np.float32)
    info=dict(action_source='scripted_intervention',executed_action=Client.teacher_action.tolist(),
              policy_action=zero[0].tolist(),episode_seed=9,episode_step=1)
    with pytest.raises(ValueError,match='executed action'):
        replay.add(batched,batched,zero,np.zeros(1),np.zeros(1),[info])
    replay.add(batched,batched,Client.teacher_action[None],np.zeros(1),np.zeros(1),[info])
    plain=dict(info,action_source='policy',executed_action=zero[0].tolist())
    for _ in range(2):replay.add(batched,batched,zero,np.zeros(1),np.zeros(1),[plain])
    assert replay.counts()['scripted_intervention']==0 and replay.sample_scripted(2) is None
    env.close()


def test_collect_source_explicit_and_online_mode_rejects_double_arbitration(tmp_path):
    env=environment(tmp_path/'collect',mode='none');env.reset(seed=2)
    action,_=env.client.teacher();_,_,_,_,info=env.step(action,source='scripted_demonstration')
    assert info['action_source']=='scripted_demonstration'
    assert info['policy_action'] is None
    env.close()
    env=environment(tmp_path/'train');env.reset(seed=2)
    with pytest.raises(ValueError):env.step(Client.teacher_action,source='scripted_demonstration')
    env.close()


def test_small_initial_exploration_and_exact_reload(tmp_path):
    env=environment(tmp_path/'env')
    model=ScriptedInterventionSAC('MultiInputPolicy',env,buffer_size=40,learning_starts=2,batch_size=4,
        policy_kwargs=dict(net_arch=[16,16]),replay_buffer_class=ScriptedReplayBuffer,
        initial_policy_std=.03,ent_coef='auto_0.01',target_entropy=-12,seed=12,device='cpu')
    np.testing.assert_allclose(model.actor.log_std.bias.detach().numpy(),np.log(.03),atol=1e-6)
    model.learn(10);model.save(tmp_path/'model.zip')
    reloaded=ScriptedInterventionSAC.load(tmp_path/'model.zip',device='cpu')
    for k,v in model.actor.state_dict().items():assert torch.equal(v,reloaded.actor.state_dict()[k])
    assert reloaded.initial_policy_std==.03 and reloaded.target_entropy==-12
    assert reloaded.intervention_bc_updates==model.intervention_bc_updates
    env.close()


def test_bc_only_saves_model_without_online_steps_and_rule_eval_is_separate(tmp_path):
    env=environment(tmp_path/'env')
    demos=tmp_path/'demos';demos.mkdir();records=[]
    zeros={k:np.zeros((4,*space.shape),np.float32) for k,space in env.observation_space.spaces.items()}
    for seed,split in [(10,'train'),(11,'val')]:
        path=demos/f'{seed}.npz';np.savez_compressed(path,**zeros,actions=np.tile(Client.teacher_action,(4,1)))
        records.append(dict(seed=seed,split=split,success=True,file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (demos/'dataset.json').write_text(json.dumps(dict(schema=env.schema,config=env.config,episodes=records)))
    a=args(tmp_path/'bc',steps=0,bc_steps=5,demos=demos,bc_checkpoint_steps=2)
    train_s0(a,env)
    assert not env.client.seeds and not env.client.commands
    report=json.loads((a.output/'training_report.json').read_text())
    assert report['sac_updates']==0 and report['num_timesteps']==0 and report['replay_size']==0
    assert json.loads((a.output/'bc_validation.json').read_text())['splits']['val']['samples']==4
    history=json.loads((a.output/'bc_history.json').read_text())
    assert [r['bc_updates'] for r in history]==[2,4,5]
    for step in [2,4,5]:
        checkpoint=a.output/'bc_checkpoints'/f'update_{step:08d}'
        assert json.loads((checkpoint/'system0.json').read_text())['initial_bc_steps']==step
        assert json.loads((checkpoint/'system0.json').read_text())['num_timesteps']==0
    env.close()
    rule=environment(tmp_path/'ruleenv',mode='none');out=tmp_path/'rule';out.mkdir()
    evaluate_rule(SimpleNamespace(system1='gt',seed=950,episodes=2,output=out,fixed_socket_pose=[0,0,0]),rule)
    r=json.loads((out/'rule_evaluation.json').read_text());assert r['successes']==2
    assert all(x['teacher_requests']==12 for x in r['cases'])
    assert not (out/'dataset.json').exists()
    assert rule.client.reset_options==[{'socket_pose':dict(dx_mm=0.,dy_mm=0.,yaw_deg=0.)}]*2
    rule.close()


def test_goal_only_uses_common_target_state_without_calling_waypoint_generator(tmp_path):
    path=environment(tmp_path/'path',mode='none');goal=environment(tmp_path/'goal',mode='none',reference_input='goal-only')
    a,_=path.reset(seed=10);b,_=goal.reset(seed=10)
    assert a['reference'][:-9].any() and not b['reference'][:-9].any()
    np.testing.assert_array_equal(a['reference'][-9:],b['reference'][-9:])
    np.testing.assert_array_equal(a['history'],b['history'])
    assert path.observation_space==goal.observation_space
    def forbidden(*args):raise AssertionError('goal-only must not generate a waypoint sequence')
    goal.provider.features=forbidden
    goal.step(np.zeros(6,np.float32))
    path.close();goal.close()


def test_goal_only_demo_conversion_changes_no_common_observations_or_labels(tmp_path):
    from omi_hil_rl.training.hierarchical_insertion.cli import dataset_rows,bc_indices,episode_cases
    path=environment(tmp_path/'path');goal=environment(tmp_path/'goal',reference_input='goal-only')
    d=tmp_path/'data';d.mkdir();ref=np.arange(3*57,dtype=np.float32).reshape(3,57)
    hist=np.ones((3,76),np.float32);act=np.ones((3,6),np.float32)*.2;stages=np.array([0,1,3])
    f=d/'sample.npz';np.savez(f,reference=ref,history=hist,actions=act,stages=stages)
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    (d/'dataset.json').write_text(json.dumps(dict(schema=path.schema,config=path.config,episodes=[dict(seed=1,split='train',success=True,file=f.name,sha256=digest)])))
    x,_=dataset_rows(d,goal.schema)
    assert not x['reference'][:,:48].any()
    np.testing.assert_array_equal(x['reference'][:,48:],ref[:,48:])
    np.testing.assert_array_equal(x['history'],hist);np.testing.assert_array_equal(x['actions'],act)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
    np.random.seed(3)
    ids=bc_indices(dict(actions=np.zeros((1000,6)),stages=np.r_[np.zeros(900),np.ones(40),np.full(30,2),np.full(30,3)]),1000,'phase-balanced')
    bins=np.bincount(np.searchsorted([900,940,970],ids,side='right'),minlength=4)
    assert np.all((bins>180)&(bins<320))
    plan=[dict(seed=1,split='train',socket_pose=dict(dx_mm=-1,dy_mm=0,yaw_deg=0)),dict(seed=2,split='val',socket_pose=dict(dx_mm=1,dy_mm=0,yaw_deg=0))]
    p=d/'plan.json';p.write_text(json.dumps(plan))
    assert episode_cases(SimpleNamespace(episode_plan=p,episodes=2),collect=True)==plan
    path.close();goal.close()


def test_balanced_target_schedule_and_explicit_eval_override(tmp_path):
    schedule=[dict(dx_mm=-1.,dy_mm=0.,yaw_deg=0.),dict(dx_mm=1.,dy_mm=0.,yaw_deg=0.)]
    env=environment(tmp_path,target_schedule=schedule)
    env.reset(seed=100);assert env.client.reset_options[-1]['socket_pose']==schedule[0]
    env.reset();assert env.client.reset_options[-1]['socket_pose']==schedule[1]
    override=dict(dx_mm=0.,dy_mm=0.,yaw_deg=0.)
    env.reset(seed=102,options=dict(socket_pose=override));assert env.client.reset_options[-1]['socket_pose']==override
    env.close()


def test_std_cap_optimizer_references_actor_lr_and_reload(tmp_path):
    env=environment(tmp_path/'env')
    m=ScriptedInterventionSAC('MultiInputPolicy',env,buffer_size=40,learning_starts=2,batch_size=4,
        policy_kwargs=dict(net_arch=[16,16]),replay_buffer_class=ScriptedReplayBuffer,
        initial_policy_std=.02,max_policy_std=.03,actor_learning_rate=1e-5,seed=7,device='cpu')
    assert any(p is m.actor.log_std.weight for g in m.actor.optimizer.param_groups for p in g['params'])
    with torch.no_grad():m.actor.log_std.bias.fill_(2.)
    obs,_=env.reset(seed=3);t={k:torch.from_numpy(v[None]) for k,v in obs.items()}
    assert float(m.actor.get_action_dist_params(t)[1].exp().max())<=.030001
    m.learn(10)
    assert m.actor.optimizer.param_groups[0]['lr']==1e-5 and m.critic.optimizer.param_groups[0]['lr']==3e-4
    m.save(tmp_path/'capped.zip');loaded=ScriptedInterventionSAC.load(tmp_path/'capped.zip',device='cpu')
    assert loaded.max_policy_std==.03 and loaded.actor_learning_rate==1e-5
    assert float(loaded.actor.get_action_dist_params(t)[1].exp().max())<=.030001
    env.close()


def test_initial_pose_reset_is_opt_in_and_preserves_schema(tmp_path):
    from omi_hil_rl.training.hierarchical_insertion.cli import case_reset_options
    env=environment(tmp_path,mode='none')
    spec=dict(gap_mm=10.,lateral_mm=2.,vertical_mm=0.,pitch_deg=2.,yaw_deg=0.)
    schema=copy.deepcopy(env.schema)
    with pytest.raises(ValueError,match='does not support'):
        env.reset(seed=40,options={'initial_pose':spec})
    env.client.metadata['reset_capabilities']={'initial_pose':'gripper-centered-gap-offset-yaw-pitch-v1'}
    options=case_reset_options(dict(initial_pose=spec,socket_pose=dict(dx_mm=.5,dy_mm=.5,yaw_deg=0.)))
    env.reset(seed=40,options=options)
    assert env.client.reset_options[-1]==options
    assert env.schema==schema
    assert env.client.teacher_total==0
    with pytest.raises(ValueError,match='bounds'):
        env.reset(seed=41,options={'initial_pose':dict(spec,pitch_deg=20.)})


def reset_distribution():
    return dict(version='socket-and-relative-gripper-v1',salt=20261126,
        socket_pose=dict(dx_mm=[-5,5],dy_mm=[-5,5],yaw_deg=[0,0]),
        initial_pose=dict(gap_mm=[30,40],lateral_mm=[-10,10],vertical_mm=[-2,2],pitch_deg=[-5,5],yaw_deg=[-5,5]))


def test_reset_sampler_reproducible_bounded_and_does_not_change_global_rng():
    from omi_hil_rl.training.hierarchical_insertion.randomization import validate_reset_distribution,sample_reset
    spec=validate_reset_distribution(reset_distribution())
    np.random.seed(12);expected=np.random.random(4);np.random.seed(12)
    assert sample_reset(100,spec)==sample_reset(100,spec)
    assert sample_reset(100,spec)!=sample_reset(101,spec)
    np.testing.assert_array_equal(np.random.random(4),expected)
    for seed in range(100):
        row=sample_reset(seed,spec)
        for group in ['socket_pose','initial_pose']:
            for key,value in row[group].items():assert spec[group][key][0]<=value<=spec[group][key][1]
    for bad in [dict(spec,version='unknown'),dict(spec,salt=-1),dict(spec,initial_pose=dict(spec['initial_pose'],gap_mm=[40,30]))]:
        with pytest.raises(ValueError):validate_reset_distribution(bad)


def test_randomized_training_reset_is_paired_and_explicit_options_override(tmp_path):
    spec=reset_distribution();path=environment(tmp_path/'path',reset_distribution=spec)
    goal=environment(tmp_path/'goal',reference_input='goal-only',reset_distribution=spec)
    path.reset(seed=450000);goal.reset(seed=450000)
    assert path.client.reset_options[-1]==goal.client.reset_options[-1]
    assert path.config['reset_distribution']==spec
    before=copy.deepcopy(path.client.reset_options[-1]);path.reset(seed=450001)
    assert path.client.reset_options[-1]!=before
    override=dict(socket_pose=dict(dx_mm=0.,dy_mm=0.,yaw_deg=0.),initial_pose=dict(gap_mm=35.,lateral_mm=0.,vertical_mm=0.,pitch_deg=0.,yaw_deg=0.))
    path.reset(seed=450000,options=override);assert path.client.reset_options[-1]==override
    path.close();goal.close()


def test_random_distribution_does_not_silently_exceed_worker_range(tmp_path):
    env=environment(tmp_path,reset_distribution=reset_distribution());client=env.client
    client.metadata['execution_config']['socket_pose_randomization']['translation_mm']=3.
    with pytest.raises(ValueError,match='worker socket range'):
        HierarchicalEnv(client,tmp_path,reset_distribution=reset_distribution())
    with pytest.raises(ValueError,match='choose'):
        HierarchicalEnv(client,tmp_path,reset_distribution=reset_distribution(),target_schedule=[dict(dx_mm=0.,dy_mm=0.,yaw_deg=0.)])
    env.close()
