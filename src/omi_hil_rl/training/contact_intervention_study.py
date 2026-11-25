"""Ten training demonstrations, BC controls and twenty rule-assisted RL episodes.

All evaluation commands are policy-only. The teacher's state is training-only.
Uses OMI's actual SAC, transition replay, single-frame recording and checkpoints.
"""
import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import time
import shutil

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3.common.type_aliases import DictReplayBufferSamples

from omi_hil_rl.hil.exchange import EpisodeSpool,atomic_json,atomic_torch,import_ready,publish,owner_lock
from omi_hil_rl.hil.observation_storage import FrameWriter
from omi_hil_rl.hil.networks import Actor,SAC,VERSION,load_actor
from omi_hil_rl.hil.shutdown import graceful_stop
from omi_hil_rl.hil.exploration import GaussianExploration
from omi_shapeforge.sim.contact_teacher import ContactInsertionTeacher
from .contact_study_env import StudyConfig,StudyEnv
from .shapeforge_config import ShapeForgeConfig,sha256,visual_recipe
from .shapeforge_train import action_from_actor
from .scripted_demonstrations import ScriptedDemonstrations,mixed_batch
from .transition_replay import TransitionReplay
from .read_only_study_replay import ReadOnlyStudyReplay


def settings(root):
    p=json.loads((root/'protocol.json').read_text())
    base=ShapeForgeConfig.from_scene(p['scene'],p['max_steps'])
    if base.scene_sha256!=p['scene_sha256'] or base.manifest_sha256!=p['scene_manifest_sha256']:
        raise ValueError('study scene changed')
    return p,StudyConfig(base,p['gamma'])


def initialize(root,scene,pretrained):
    root.mkdir(parents=True,exist_ok=False)
    base=ShapeForgeConfig.from_scene(scene,350)
    p=dict(scene=str(Path(scene).resolve()),scene_sha256=base.scene_sha256,scene_manifest_sha256=base.manifest_sha256,
        pretrained=str(Path(pretrained).resolve()),pretrained_sha256=sha256(pretrained),max_steps=350,gamma=.995,
        training_seeds=list(range(500,510)),validation_seeds=[520,521],final_test_seeds=list(range(700,704)),
        rl_seeds=list(range(1000,1020)),joint_jitter_rad=.0005,bc_steps=3000,bc_batch=16,
        critic_warmup=1000,updates_per_online_transition=1,rl_batch=32,bc_weight=10.,actor_lr=1e-5,
        evaluation='no teacher; deterministic policy; original success; force>10N stops and counts as failure',
        intervention='take over for lateral>0.25mm, angle>0.004rad, force>6N or stalled; release hysteresis',
        selection='BC candidate selected by validation-only closed-loop results, then weighted validation action error',
        source_sha256={str(Path(__file__)):sha256(__file__)})
    atomic_json(root/'protocol.json',p)
    cfg=StudyConfig(base,p['gamma']);atomic_json(root/'contract.json',cfg.replay_contract())
    torch.manual_seed(7);recipe=visual_recipe(pretrained)
    actor=Actor(recipe);actor.encoder.initialize_pretrained(torch.load(pretrained,map_location='cpu',weights_only=True))
    atomic_torch(root/'initial_actor.pt',dict(version=VERSION,recipe=recipe,contract=cfg.replay_contract(),updates=0,actor=actor.state_dict()))


def collect(root):
    p,cfg=settings(root);out=root/'demonstrations';out.mkdir(exist_ok=False);(out/'frames').mkdir()
    contract=cfg.replay_contract();env=StudyEnv(cfg);records=[];attempts=[]
    try:
        for split,seeds in [('training',p['training_seeds']),('validation',p['validation_seeds'])]:
            for seed in seeds:
                offset=np.random.default_rng(seed).uniform(-p['joint_jitter_rad'],p['joint_jitter_rad'],7)
                obs,info=env.reset(seed=seed,options={'joint_offset':offset});teacher=ContactInsertionTeacher();episode=f'rule_{seed:06d}'
                spool=EpisodeSpool(out,episode,contract,origin='scripted_demo',policy_version=-1,frame_writer=FrameWriter(out/'frames'/episode))
                stamp=info['simulation_time_ns'];trace=[]
                for step in range(p['max_steps']):
                    action,audit=teacher.act(env);nxt,reward,term,trunc,info=env.step(action)
                    audit.update(reward_terms=info['reward_terms'],contact={k:info[k] for k in ['insertion_depth_mm','alignment_angle_rad','lateral_error_mm','contact_force_N','step_peak_penetration_mm']})
                    spool.append(obs,nxt,reward,term,trunc,dict(episode=episode,step=step,action_source='scripted',is_success=info['is_success'],
                        executed_action=action,command_status='accepted_simulation_servo_target',observation_time_ns=stamp,
                        next_observation_time_ns=info['simulation_time_ns'],command_audit=audit))
                    obs,stamp=nxt,info['simulation_time_ns'];trace.append(dict(step=step,reward=reward,**audit))
                    if term or trunc:break
                success=bool(info['is_success']);spool.finish(success)
                atomic_json(spool.directory/'trace.json',trace)
                row=dict(episode=episode,split=split,seed=seed,joint_offset=offset.tolist(),success=success,steps=spool.count)
                attempts.append(row)
                if success:records.append(dict(row,ready_sha256=sha256(spool.directory/'ready.json'),sample_sha256=[sha256(spool.directory/f'{i:06d}.npz') for i in range(spool.count)]))
                print('DEMO',row,flush=True)
        manifest=dict(version='shapeforge-scripted-demonstrations-v1',contract=contract,episodes=records,attempts=attempts,
            successful_episodes=len(records),total_transitions=sum(r['steps'] for r in records),source='privileged rule, not human',
            final_test_seeds_not_used_for_demonstrations=p['final_test_seeds'])
        atomic_json(out/'dataset.json',manifest)
        if sum(r['split']=='training' for r in records)!=10:raise RuntimeError('ten successful BC training episodes required')
    finally:env.close()


@torch.inference_mode()
def errors(actor,data,device,axis_weights):
    total=np.zeros(6);count=0
    for start in range(0,len(data),32):
        b=data.batch(range(start,min(start+32,len(data))))
        obs={k:v.to(device) for k,v in b.observations.items()}
        diff=actor.sample(obs,True)[0]-b.actions.to(device)
        total+=diff.square().sum(0).cpu().numpy();count+=len(b.actions)
    per=total/count
    return dict(mse=float(per.mean()),mse_per_axis=per.tolist(),weighted_mse=float((per*np.array(axis_weights)).mean()))


def evaluate_actor(actor,cfg,seeds,device,output,*,render=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);env=StudyEnv(cfg);rows=[];frames=[]
    try:
        for case,seed in enumerate(seeds):
            offset=np.random.default_rng(seed).uniform(-.0005,.0005,7)
            obs,info=env.reset(seed=seed,options={'joint_offset':offset});trace=[];peak=0.;abort=False
            if render and case==0:frames.append(env.render())
            for step in range(cfg.base.max_steps):
                action=action_from_actor(actor,obs,device,True);obs,reward,term,trunc,info=env.step(action)
                peak=max(peak,info['contact_force_N'])
                trace.append(dict(step=step+1,action=action.tolist(),**{k:info[k] for k in ['insertion_depth_mm','alignment_angle_rad','lateral_error_mm','contact_force_N','step_peak_penetration_mm','is_success','failure']}))
                if render and case==0:frames.append(env.render())
                abort=info['contact_force_N']>10
                if term or trunc or abort:break
            row=dict(seed=seed,steps=step+1,is_success=bool(info['is_success'] and not abort),force_abort=abort,
                original_geometric_success=bool(info['is_success']),
                depth_mm=info['insertion_depth_mm'],angle_rad=info['alignment_angle_rad'],lateral_mm=info['lateral_error_mm'],
                peak_contact_force_N=peak,failure=info['failure'],teacher_interventions=0)
            rows.append(row);atomic_json(output/f'trace_{seed}.json',trace);print('EVAL',row,flush=True)
        if frames:imageio.mimsave(output/'policy.gif',frames,duration=100,loop=0)
        result=dict(cases=rows,success_rate=sum(x['is_success'] for x in rows)/len(rows),interventions_enabled=False,replay_written=False,
                    mean_angle_rad=float(np.mean([x['angle_rad'] for x in rows])))
        atomic_json(output/'report.json',result);return result
    finally:env.close()


def evaluate_once(actor,cfg,seeds,device,output,render=False):
    output=Path(output)
    if (output/'report.json').exists():return json.loads((output/'report.json').read_text())
    if output.exists():output.rename(output.with_name(output.name+f'.incomplete_{time.time_ns()}'))
    return evaluate_actor(actor,cfg,seeds,device,output,render=render)


def train_bc(root,name,rotation_weight,device):
    p,cfg=settings(root);out=root/name;out.mkdir(exist_ok=False)
    data=ScriptedDemonstrations(root/'demonstrations',cfg.replay_contract());val=ScriptedDemonstrations(root/'demonstrations',cfg.replay_contract(),split='validation')
    actor,_,recipe=load_actor(root/'initial_actor.pt',cfg.replay_contract(),device)
    torch.manual_seed(11);np.random.seed(11)
    weights=[1,1,1,rotation_weight,rotation_weight,rotation_weight];w=torch.tensor(weights,device=device)
    optimizer=torch.optim.Adam([x for x in actor.parameters() if x.requires_grad],lr=3e-4)
    best=float('inf');best_step=0;history=[]
    for step in range(1,p['bc_steps']+1):
        if step==1001:
            for group in optimizer.param_groups:group['lr']=1e-4
        b=data.sample(p['bc_batch']);obs={k:v.to(device) for k,v in b.observations.items()}
        raw=actor.head(actor.encoder(obs))[:,:6];target=torch.atanh(b.actions.to(device).clamp(-.999,.999))
        loss=((raw-target).square()*w).mean()
        if not torch.isfinite(loss):raise RuntimeError('nonfinite BC loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([x for x in actor.parameters() if x.requires_grad],5.,error_if_nonfinite=True);optimizer.step()
        if step%250==0 or step==1:
            score=errors(actor,val,device,weights);row=dict(step=step,train_loss=float(loss.detach()),validation=score);history.append(row)
            atomic_json(out/'history.json',history);print(name,row,flush=True)
            if score['weighted_mse']<best:
                best=score['weighted_mse'];best_step=step
                atomic_torch(out/'actor.pt',dict(version=VERSION,contract=cfg.replay_contract(),recipe=recipe,updates=0,actor=actor.state_dict(),training_method='scripted_behavior_cloning',bc_steps=step))
    actor,_,_=load_actor(out/'actor.pt',cfg.replay_contract(),device)
    with torch.no_grad():actor.head[-1].weight[6:].zero_();actor.head[-1].bias[6:].fill_(np.log(.01))
    state=torch.load(out/'actor.pt',map_location=device,weights_only=True);state['actor']=actor.state_dict();atomic_torch(out/'actor.pt',state)
    atomic_json(out/'report.json',dict(training_episodes=data.episode_ids,validation_episodes=val.episode_ids,selected_step=best_step,updates=p['bc_steps'],
        rotation_weight=rotation_weight,training=errors(actor,data,device,weights),validation=errors(actor,val,device,weights)))
    evaluate_actor(actor,cfg,p['validation_seeds'],device,out/'validation_closed_loop',render=True)


def intervention_batch(replay,size):
    buf=replay.buffer
    with buf._lock:
        candidates=np.flatnonzero(buf._arrays['transition_action_source'][:buf.size()]==b'scripted_intervention')
        if not len(candidates):return None
        ids=np.random.choice(candidates,size,replace=True)
        return DictReplayBufferSamples(observations={k:torch.from_numpy(v[ids,0].copy()) for k,v in buf.observations.items()},
            next_observations={k:torch.from_numpy(v[ids,0].copy()) for k,v in buf.next_observations.items()},
            actions=torch.from_numpy(buf.actions[ids,0].copy()),rewards=torch.from_numpy(buf.rewards[ids,0,None].copy()),
            dones=torch.from_numpy((buf.dones[ids,0]*(1-buf.timeouts[ids,0]))[:,None].copy()))


class Takeover:
    def __init__(self):
        self.active=False;self.age=0;self.teacher=ContactInsertionTeacher();self.previous=np.zeros(6);self.depths=[];self.retreat_to=None

    def choose(self,env,policy):
        m=env.measurements();self.depths.append(m['insertion_depth_mm'])
        stalled=len(self.depths)>20 and abs(self.depths[-1]-self.depths[-20])<.05 and m['insertion_depth_mm']<50.9
        reasons=[]
        if m['lateral_error_mm']>.25:reasons.append('lateral')
        if m['alignment_angle_rad']>.004:reasons.append('rotation')
        if m['contact_force_N']>6:reasons.append('contact_force')
        if stalled:reasons.append('stalled')
        if not self.active and reasons:
            self.active=True;self.age=0;self.teacher.reset();self.teacher.previous=self.previous.copy()
        if self.active and self.age>=8 and m['lateral_error_mm']<.15 and m['alignment_angle_rad']<.0015 and m['contact_force_N']<3 and self.retreat_to is None:
            self.active=False
        if self.active:
            self.age+=1
            if self.retreat_to is None and (m['contact_force_N']>6 or stalled):self.retreat_to=m['insertion_depth_mm']-2.
            if self.retreat_to is not None and m['insertion_depth_mm']<=self.retreat_to:
                self.retreat_to=None;self.teacher.phase='align'
            if self.retreat_to is not None:
                err=env._error();axis=-np.array(env.manifest['socket_to_world']['rotation'])[:,1]
                lateral=err[:3]-axis*(err[:3]@axis)
                desired=np.clip(np.r_[lateral-axis*.002,err[3:]]/env.scale,-.85,.85)
                action=self.previous+np.clip(desired-self.previous,-.3,.3)
                self.teacher.previous=action.copy();phase='retreat'
            else:action,detail=self.teacher.act(env);phase=detail['phase']
            source='scripted_intervention'
        else:action=policy;phase='policy';source='policy';self.teacher.previous=np.array(action).copy()
        self.previous=np.asarray(action).copy()
        return np.asarray(action,dtype=np.float32),source,dict(reasons=reasons,phase=phase,privileged_training_gate=True)


def train_rl(root,device,resume=False,should_stop=lambda:False,variant='stochastic'):
    p,cfg=settings(root);out=root/('rl_bounded' if variant=='bounded' else 'rl')
    if resume and not (out/'learner.pt').exists():raise ValueError('no study learner to resume')
    out.mkdir(exist_ok=resume);(out/'frames').mkdir(exist_ok=resume)
    candidates=[]
    for name in ['bc_plain','bc_rotation10']:
        report=json.loads((root/name/'validation_closed_loop/report.json').read_text());fit=json.loads((root/name/'report.json').read_text())
        candidates.append((-report['success_rate'],report['mean_angle_rad'],fit['validation']['mse'],name))
    chosen=min(candidates)[-1];atomic_json(root/'selection.json',dict(candidate=chosen,criterion='validation closed-loop success, angle, action MSE; no final-test access'))
    state=torch.load(root/chosen/'actor.pt',map_location=device,weights_only=True)
    inherited_warmup=False
    if resume:
        agent=SAC.restore(torch.load(out/'learner.pt',map_location=device,weights_only=True),device=device,expected_contract=cfg.replay_contract())
    elif variant=='bounded':
        warm_path=root/'rl/after_warmup.pt'
        warm=torch.load(warm_path,map_location=device,weights_only=True)
        if warm['updates']!=p['critic_warmup']:raise ValueError('shared warmup checkpoint has wrong update count')
        warm['hyperparameters']['bc_axis_weights']=[1,1,1,10,10,10]
        agent=SAC.restore(warm,device=device,expected_contract=cfg.replay_contract())
        for name in ['actor','critic','target']:
            if not all(torch.equal(v,warm[name][k]) for k,v in getattr(agent,name).state_dict().items()):
                raise ValueError('paired initialization changed network tensors')
        inherited_warmup=True
        atomic_json(out/'initialization.json',dict(shared_warmup=str(warm_path),sha256=sha256(warm_path),
            inherited_updates=warm['updates'],all_network_tensors_equal=True,objective_change='rotation imitation weights'))
    else:
        agent=SAC(state['recipe'],cfg.replay_contract(),device=device,freeze_encoder=True,critic_warmup_updates=p['critic_warmup'],
            bc_weight=p['bc_weight'],actor_learning_rate=p['actor_lr'],gamma=p['gamma'],
            bc_axis_weights=[1,1,1,10,10,10] if variant=='bounded' else None)
        agent.initialize_bc(state,provenance=dict(source='scripted',bc=str(root/chosen/'actor.pt'),bc_sha256=sha256(root/chosen/'actor.pt')))
    data=ScriptedDemonstrations(root/'demonstrations',cfg.replay_contract())
    expected_variant=dict(variant=variant,exploration='mean_plus_clipped_gaussian' if variant=='bounded' else 'learned_pre_tanh_gaussian',
        exploration_std=.05 if variant=='bounded' else None,exploration_clip=.15 if variant=='bounded' else None,
        bc_axis_weights=[1,1,1,10,10,10] if variant=='bounded' else None)
    if (out/'variant.json').exists() and json.loads((out/'variant.json').read_text())!=expected_variant:raise ValueError('resume variant mismatch')
    atomic_json(out/'variant.json',expected_variant)
    env=StudyEnv(cfg);history=json.loads((out/'history.json').read_text()) if (out/'history.json').exists() else []
    batch=p['rl_batch']
    if not resume and not inherited_warmup:np.random.seed(19);torch.manual_seed(19)
    replay=(TransitionReplay.reopen(out/'replay',expected_contract=cfg.replay_contract(),prefetch=False) if resume else
            TransitionReplay(out/'replay',cfg.replay_contract(),4000,prefetch=False))
    update_in_progress=False
    with owner_lock(out,'study'),replay:
        try:
            publish(out,agent)
            while agent.updates<p['critic_warmup']:
                if should_stop():raise InterruptedError('stopped during critic warmup; checkpoint preserved')
                update_in_progress=True
                metrics=agent.update(data.sample(batch),demonstration_batch=data.sample(batch))
                update_in_progress=False
                if agent.updates%100==0:
                    publish(out,agent);print('CRITIC_WARMUP',metrics,flush=True)
            publish(out,agent)
            if not (out/'after_warmup.pt').exists():atomic_torch(out/'after_warmup.pt',agent.checkpoint())
            pending=out/'pending_episode.json'
            if pending.exists():
                stale=json.loads(pending.read_text())
                if stale['episode']<=len(history) and agent.updates>=stale['target_updates']:pending.unlink()
            for number in range(len(history),len(p['rl_seeds'])):
                seed=p['rl_seeds'][number];pending=out/'pending_episode.json'
                if pending.exists():
                    row=json.loads(pending.read_text())
                    if row['episode']!=number+1:raise ValueError('pending episode/history mismatch')
                    ep=out/'episodes'/row['spool_episode']
                    if not (ep/'ready.json').exists():
                        staged=json.loads((ep/'staging.json').read_text())
                        atomic_json(ep/'ready.json',dict(staged,count=row['steps'],keep=True,episode_success=row['assisted_success'],reason='completed collection recovered before import'))
                    import_ready(out,replay)
                else:
                    attempt=len(list((out/'episodes').glob(f'episode_{number:06d}*')))
                    obs,info=env.reset(seed=seed);gate=Takeover();episode=f'episode_{number:06d}_attempt_{attempt}';version=agent.updates
                    exploration=GaussianExploration(.05,.15,seed=seed+142)
                    spool=EpisodeSpool(out,episode,cfg.replay_contract(),policy_version=version,frame_writer=FrameWriter(out/'frames'/episode))
                    stamp=info['simulation_time_ns'];interventions=0;events=0;last_source='policy';trace=[]
                    for step in range(p['max_steps']):
                        if should_stop():
                            spool.finish(False,reason='interrupted partial episode excluded')
                            raise InterruptedError('stopped during collection; clean previous learner preserved')
                        proposal=agent.act(obs,variant=='bounded');action,source,audit=gate.choose(env,proposal)
                        if variant=='bounded' and source=='policy':
                            action,noise=exploration.apply(action)
                            gate.previous=action.copy();gate.teacher.previous=action.copy()
                            audit['exploration']=noise
                        else:audit['exploration']=None if source!='policy' else {'mode':'learned_pre_tanh_gaussian'}
                        interventions+=source!='policy';events+=source!='policy' and last_source=='policy';last_source=source
                        nxt,reward,term,trunc,info=env.step(action)
                        audit.update(policy_action=proposal.tolist(),executed_action=action.tolist(),reward_terms=info['reward_terms'],
                            joint_targets=info['joint_targets'].tolist(),measured_tcp_delta_m=info['measured_tcp_delta_m'].tolist(),
                            contact={k:info[k] for k in ['insertion_depth_mm','alignment_angle_rad','lateral_error_mm','contact_force_N','step_peak_penetration_mm']})
                        spool.append(obs,nxt,reward,term,trunc,dict(episode=episode,step=step,action_source=source,is_success=info['is_success'],
                            executed_action=action,command_status='accepted_simulation_servo_target',observation_time_ns=stamp,
                            next_observation_time_ns=info['simulation_time_ns'],command_audit=audit))
                        obs,stamp=nxt,info['simulation_time_ns'];trace.append(dict(step=step,reward=reward,source=source,**audit))
                        if term or trunc:break
                    row=dict(episode=number+1,seed=seed,steps=spool.count,assisted_success=info['is_success'],intervention_steps=interventions,
                        intervention_events=events,intervention_fraction=interventions/spool.count,
                        unassisted_training_success=bool(info['is_success'] and interventions==0),policy_version=version,
                        spool_episode=episode,
                        target_updates=p['critic_warmup']+(sum(x['steps'] for x in history)+spool.count)*p['updates_per_online_transition'])
                    atomic_json(spool.directory/'trace.json',trace)
                    atomic_json(pending,row);spool.finish(True);import_ready(out,replay)
                start_updates=agent.updates
                while agent.updates<row['target_updates']:
                    if should_stop():raise InterruptedError('stopped during updates; pending update target preserved')
                    correction=intervention_batch(replay,batch//4)
                    demo=data.sample(batch//2) if correction is None else mixed_batch(data.sample(batch//4),correction)
                    qbatch=mixed_batch(replay.buffer.sample(batch//2),demo)
                    update_in_progress=True
                    metrics=agent.update(qbatch,demonstration_batch=demo)
                    update_in_progress=False
                    atomic_json(out/'last_update.json',metrics)
                    if agent.updates%50==0:publish(out,agent)
                publish(out,agent);atomic_torch(out/f'learner_episode_{number+1:02d}.pt',agent.checkpoint())
                row.update(learner_updates=agent.updates,updates_this_episode=row['steps']*p['updates_per_online_transition'],
                    last_metrics=json.loads((out/'last_update.json').read_text()))
                history.append(row);atomic_json(out/'history.json',history);print('RL_EPISODE',json.dumps(row),flush=True)
                pending.unlink()
                if number+1 in (5,10,20):
                    evaluate_once(agent.actor,cfg,p['validation_seeds'],device,out/f'validation_{number+1:02d}')
            atomic_json(out/'report.json',dict(episodes=history,updates=agent.updates,bc_candidate=chosen,
                total_intervention_steps=sum(x['intervention_steps'] for x in history),total_steps=sum(x['steps'] for x in history),
                assisted_successes=sum(x['assisted_success'] for x in history),human_actions=0,variant=expected_variant))
        finally:
            env.close()
            if not update_in_progress:publish(out,agent)
    # Locked final seeds are first used only after all twenty training rounds.
    bc,_,_=load_actor(root/chosen/'actor.pt',cfg.replay_contract(),device)
    evaluate_once(bc,cfg,p['final_test_seeds'],device,out/'final_test_bc',render=True)
    evaluate_once(agent.actor,cfg,p['final_test_seeds'],device,out/'final_test_rl',render=True)


def supervised_control(root,device,rotation_weight=1.):
    """Same collected intervention labels, actor optimizer budget, no Q learning.

    This is a retrospective equal-data control, not identical collection timing.
    Its settings are fixed before final-test comparison, with no test selection.
    """
    p,cfg=settings(root);out=root/('bc_same_intervention_data' if rotation_weight==1 else 'bc_same_intervention_data_rotation10');out.mkdir(exist_ok=False)
    chosen=json.loads((root/'selection.json').read_text())['candidate']
    actor,_,recipe=load_actor(root/chosen/'actor.pt',cfg.replay_contract(),device)
    actor.encoder.requires_grad_(False)
    optimizer=torch.optim.Adam(actor.head.parameters(),lr=p['actor_lr'])
    data=ScriptedDemonstrations(root/'demonstrations',cfg.replay_contract())
    final=torch.load(root/'rl/learner.pt',map_location='cpu',weights_only=True)
    count=final['updates']//2-p['critic_warmup']//2;np.random.seed(39);torch.manual_seed(39)
    with ReadOnlyStudyReplay(root/'rl/replay',cfg.replay_contract()) as replay:
        for step in range(count):
            correction=intervention_batch(replay,p['rl_batch']//4)
            batch=data.sample(p['rl_batch']//2) if correction is None else mixed_batch(data.sample(p['rl_batch']//4),correction)
            obs={k:v.to(device) for k,v in batch.observations.items()}
            prediction=actor.sample(obs,True,detach_encoder=True)[0]
            loss=p['bc_weight']*((prediction-batch.actions.to(device)).square()*torch.tensor([1,1,1,rotation_weight,rotation_weight,rotation_weight],device=device)).mean()
            SAC._optimize(optimizer,loss,actor.head.parameters())
            if step%250==0:print('BC_SAME_DATA',step,float(loss.detach()),flush=True)
    atomic_torch(out/'actor.pt',dict(version=VERSION,recipe=recipe,contract=cfg.replay_contract(),actor=actor.state_dict(),updates=0))
    atomic_json(out/'report.json',dict(actor_updates=count,critic_updates=0,source='initial demos plus exactly the retained RL intervention labels',
        retrospective=True,optimizer_lr=p['actor_lr'],imitation_weight=p['bc_weight'],rotation_weight=rotation_weight,final_test_used_for_training=False))
    evaluate_actor(actor,cfg,p['final_test_seeds'],device,out/'final_test',render=True)


def weighted_rl_control(root,device):
    """Prespecified replay-only control: stronger rotation BC anchor, same data."""
    p,cfg=settings(root);out=root/'rl_rotation_anchor_control';out.mkdir(exist_ok=False)
    chosen=json.loads((root/'selection.json').read_text())['candidate']
    state=torch.load(root/chosen/'actor.pt',map_location=device,weights_only=True)
    agent=SAC(state['recipe'],cfg.replay_contract(),device=device,freeze_encoder=True,critic_warmup_updates=p['critic_warmup'],
        bc_weight=p['bc_weight'],actor_learning_rate=p['actor_lr'],gamma=p['gamma'],bc_axis_weights=[1,1,1,10,10,10])
    agent.initialize_bc(state,provenance=dict(source='scripted',bc=str(root/chosen/'actor.pt'),retrospective_replay_control=True))
    data=ScriptedDemonstrations(root/'demonstrations',cfg.replay_contract());np.random.seed(49);torch.manual_seed(49)
    target=int(json.loads((root/'rl/report.json').read_text())['updates']);batch=p['rl_batch']
    with ReadOnlyStudyReplay(root/'rl/replay',cfg.replay_contract()) as replay:
        while agent.updates<target:
            if agent.updates<p['critic_warmup']:qbatch=demo=data.sample(batch)
            else:
                correction=intervention_batch(replay,batch//4)
                demo=data.sample(batch//2) if correction is None else mixed_batch(data.sample(batch//4),correction)
                qbatch=mixed_batch(replay.buffer.sample(batch//2),demo)
            metrics=agent.update(qbatch,demonstration_batch=demo)
            if agent.updates%250==0:
                publish(out,agent);atomic_json(out/'metrics.json',metrics);print('ROTATION_ANCHOR',metrics,flush=True)
    publish(out,agent)
    atomic_json(out/'report.json',dict(updates=agent.updates,bc_axis_weights=[1,1,1,10,10,10],
        retrospective_replay_control=True,collection_timing_matched=False,final_test_used_for_training=False))
    evaluate_actor(agent.actor,cfg,p['validation_seeds'],device,out/'validation')
    evaluate_actor(agent.actor,cfg,p['final_test_seeds'],device,out/'final_test',render=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['init','collect','bc','rl','bc-control','weighted-rl-control'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--scene',type=Path);parser.add_argument('--pretrained',type=Path)
    parser.add_argument('--name',default='bc_plain');parser.add_argument('--rotation-weight',type=float,default=1.)
    parser.add_argument('--device',default='cuda');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--variant',choices=['stochastic','bounded'],default='stochastic')
    a=parser.parse_args();torch.set_num_threads(2)
    if a.stage!='init':
        directory=a.root/'invocations';directory.mkdir(exist_ok=True)
        atomic_json(directory/f'{a.stage}_{time.time_ns()}.json',dict(stage=a.stage,source_sha256={str(Path(__file__)):sha256(__file__),
            str(Path(importlib.import_module(StudyEnv.__module__).__file__)):sha256(importlib.import_module(StudyEnv.__module__).__file__)}))
        snapshot=directory/f'source_{a.stage}_{time.time_ns()}';snapshot.mkdir()
        for module in [__name__,StudyEnv.__module__,'omi_hil_rl.hil.networks','omi_hil_rl.training.transition_replay']:
            source=Path(importlib.import_module(module).__file__);shutil.copy2(source,snapshot/source.name)
    if a.stage=='init':initialize(a.root,a.scene,a.pretrained)
    elif a.stage=='collect':collect(a.root)
    elif a.stage=='bc':train_bc(a.root,a.name,a.rotation_weight,a.device)
    elif a.stage=='bc-control':supervised_control(a.root,a.device,a.rotation_weight)
    elif a.stage=='weighted-rl-control':weighted_rl_control(a.root,a.device)
    else:
        with graceful_stop() as stop:train_rl(a.root,a.device,a.resume,stop,a.variant)


if __name__=='__main__':main()
