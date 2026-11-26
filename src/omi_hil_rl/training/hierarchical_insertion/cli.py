"""Separate collect / train-s0 / evaluate / train-s1 commands for Isaac experiments."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from omi_hil_rl.training.isaac_client import IsaacClient
from .environment import HierarchicalEnv
from .reference import ReferenceConfig, socket_pose
from .system1 import VisualPredictor, image_input, pose_label, train_system1
from .intervention import INTERVENTION_VERSION, ScriptedReplayBuffer, ScriptedInterventionSAC


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_env(args,trace):
    reference=ReferenceConfig(mode=args.system1,points=args.points,spacing_mm=args.spacing_mm,
        update_steps=args.update_steps,delay_steps=args.delay_steps,translation_noise_mm=args.noise_mm,
        rotation_noise_deg=args.noise_deg,episode_bias_mm=args.bias_mm,episode_bias_deg=args.bias_deg)
    if bool(args.system1_model)!=(args.system1=='learned'):raise ValueError('learned mode and --system1-model must agree')
    client=IsaacClient(args.socket)
    try:
        predictor=VisualPredictor(args.system1_model,client.metadata['transfer_sha256'],args.device) if args.system1_model else None
        schedule_path=getattr(args,'target_schedule',None)
        schedule=json.loads(schedule_path.read_text()) if schedule_path else None
        distribution_path=getattr(args,'reset_distribution',None)
        distribution=json.loads(distribution_path.read_text()) if distribution_path else None
        env=HierarchicalEnv(client,args.transfer,reference,predictor,args.contact,args.seed,trace,args.intervention,getattr(args,'reference_input','path'),schedule,distribution)
    except BaseException:
        client.close();raise
    return env


def dataset_rows(directory, schema, split='train'):
    directory=Path(directory);meta=json.loads((directory/'dataset.json').read_text())
    source_mode=meta['schema'].get('reference_input','path')
    target_mode=schema.get('reference_input','path')
    if source_mode not in ('path','goal-only-zero-waypoints-v1') or target_mode not in ('path','goal-only-zero-waypoints-v1'):
        raise ValueError('unknown demonstration/reference input mode')
    strip=lambda s:{k:v for k,v in s.items() if k!='reference_input'}
    if strip(meta['schema'])!=strip(schema) or (source_mode!='path' and target_mode=='path'):
        raise ValueError('demonstration schema/execution mismatch')
    # Observations contain the historical reference, not a newly generated plan.
    rows=[]
    for ep in meta['episodes']:
        if ep['split']!=split or not ep['success']:continue
        f=directory/ep['file']
        if sha(f)!=ep['sha256']: raise ValueError('demonstration mutated')
        with np.load(f,allow_pickle=False) as data:
            row={k:data[k].copy() for k in ('reference','history','actions')}
            if target_mode=='goal-only-zero-waypoints-v1':row['reference'][:,:schema['reference_points']*6]=0
            if 'stages' in data:row['stages']=data['stages'].copy()
            rows.append(row)
    if not rows: raise ValueError('no successful training demonstrations')
    if len({tuple(sorted(r)) for r in rows})!=1:raise ValueError('inconsistent demonstration columns')
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},meta


def episode_cases(args, collect=False):
    path=getattr(args,'episode_plan',None)
    if path is None:
        return [dict(seed=args.seed+i,split='val' if i==args.episodes-1 else 'train') for i in range(args.episodes)]
    rows=json.loads(Path(path).read_text())
    if not isinstance(rows,list) or len(rows)!=args.episodes:raise ValueError('episode plan count mismatch')
    seeds=[]
    for row in rows:
        if type(row.get('seed')) is not int:raise ValueError('integer episode seed required')
        seeds.append(row['seed']);p=row.get('socket_pose')
        if not isinstance(p,dict) or set(p)!={'dx_mm','dy_mm','yaw_deg'} or not all(np.isfinite(float(v)) for v in p.values()):
            raise ValueError('finite explicit socket pose required')
        if row.get('initial_pose') is not None:
            from omi_shapeforge.sim.initial_pose import validate_initial_pose
            validate_initial_pose(row['initial_pose'])
        if collect and row.get('split') not in ('train','val'):raise ValueError('collection split required')
    if len(set(seeds))!=len(seeds):raise ValueError('duplicate episode seed')
    if collect and {r['split'] for r in rows}!={'train','val'}:raise ValueError('both train and val collection cases required')
    return rows


def case_reset_options(case, fallback=None):
    result=dict(fallback or {})
    result.update({k:case[k] for k in ('socket_pose','initial_pose') if case.get(k) is not None})
    return result or None


def bc_indices(data,batch_size,sampling):
    if sampling=='uniform':return np.random.randint(len(data['actions']),size=batch_size)
    if sampling!='phase-balanced' or 'stages' not in data:raise ValueError('phase-balanced BC requires stage labels')
    stages=np.unique(data['stages']);choices=np.random.choice(stages,size=batch_size);ids=np.empty(batch_size,np.int64)
    for stage in stages:
        where=np.flatnonzero(choices==stage)
        ids[where]=np.random.choice(np.flatnonzero(data['stages']==stage),size=len(where),replace=True)
    return ids


def collect(args,env):
    rows=[]
    if args.episodes<2:raise ValueError('collect at least two episodes for train/val split')
    for case in episode_cases(args,collect=True):
        seed=case['seed'];options=case_reset_options(case)
        obs,info=env.reset(seed=seed,options=options)
        initial_socket_pose=info.get('socket_pose');initial_tcp_position=info['tcp_position'];initial_tcp_rotation=info['tcp_rotation'];initial_pose_audit=info.get('initial_pose')
        buffers={k:[] for k in ('reference','history','actions','images','labels','stages')}
        while True:
            # Labels are saved separately; only GT/noisy providers can access truth.
            buffers['images'].append(image_input(env.images))
            buffers['labels'].append(pose_label(env.current,socket_pose(env.info,env.provider.manifest)))
            for k in ('reference','history'):buffers[k].append(obs[k].copy())
            depth=info['insertion_depth_mm'];seat=env.provider.manifest['shoulder_depth_mm']
            buffers['stages'].append(np.int8(0 if depth<0 else 1 if depth<5 or not info.get('entry_qualified',False) else 3 if depth>=seat-2 else 2))
            action,_=env.client.teacher();buffers['actions'].append(action)
            obs,reward,terminated,truncated,info=env.step(action,source='scripted_demonstration')
            if terminated or truncated:break
        file=f'episode_{seed}.npz'
        np.savez_compressed(args.output/file,**{k:np.stack(v) for k,v in buffers.items()})
        row=dict(seed=seed,file=file,sha256=sha(args.output/file),split=case['split'],socket_pose=initial_socket_pose,initial_tcp_position=initial_tcp_position,
            initial_tcp_rotation=initial_tcp_rotation,initial_pose=initial_pose_audit,
            success=bool(info['is_success']),steps=len(buffers['actions']),source='privileged scripted teacher; not policy or human',
            failure=info.get('failure'),teacher_requests=info.get('teacher_requests',0),recovery_completed=info.get('recovery_completed',0),
            stage_counts={str(k):int(sum(x==k for x in buffers['stages'])) for k in range(4)})
        rows.append(row);print(json.dumps(row),flush=True)
        write(args.output/'dataset.json',dict(schema=env.schema,config=env.config,episodes=rows))


def save_model(model,env,out,training_seeds,**extra):
    model.save(out/'system0.zip')
    model.save_replay_buffer(out/'replay.pkl')
    write(out/'system0.json',dict(config=env.config,training_seeds=sorted(set(training_seeds)),
        model_sha256=sha(out/'system0.zip'),replay_sha256=sha(out/'replay.pkl'),**extra))


def load_metadata(path):
    path=Path(path)
    meta=json.loads(path.with_suffix('.json').read_text())
    if sha(path)!=meta['model_sha256']:raise ValueError('System0 checkpoint changed')
    return meta


def bc_action_metrics(model,values,batch_size,device):
    predictions=[]
    with torch.inference_mode():
        for i in range(0,len(values['actions']),batch_size):
            inputs={k:torch.as_tensor(values[k][i:i+batch_size],device=device) for k in ('reference','history')}
            predictions.append(model.actor(inputs,deterministic=True).cpu().numpy())
    error=np.concatenate(predictions)-values['actions']
    return dict(samples=len(error),action_mse=float(np.mean(error**2)),
                action_rmse_per_axis=np.sqrt(np.mean(error**2,axis=0)).tolist())


def train_s0(args,env):
    if args.steps<0 or args.bc_steps<0:raise ValueError('invalid training budget')
    if getattr(args,'bc_checkpoint_steps',0)<0:raise ValueError('BC checkpoint interval must be nonnegative')
    if args.steps==0 and (args.model or not args.demos or args.bc_steps<1):
        raise ValueError('zero online steps requires fresh BC with demonstrations')
    train_seeds=[]
    env.next_seed=max(env.next_seed,args.seed)
    assisted=env.intervention=='scripted'
    algorithm=ScriptedInterventionSAC if assisted else SAC
    recipe=(dict(version=INTERVENTION_VERSION,intervention_fraction=args.intervention_fraction,
                 intervention_bc_weight=args.intervention_bc_weight) if assisted else None)
    optional={k:getattr(args,k,None) for k in ('entropy_coef','target_entropy','initial_policy_std','max_policy_std','actor_learning_rate')}
    optional={k:v for k,v in optional.items() if v is not None}
    if optional and not assisted:raise ValueError('intervention exploration settings require scripted mode')
    if assisted:recipe.update(optional)
    demo_hash=sha(Path(args.demos)/'dataset.json') if args.demos else None
    initial_bc_steps=args.bc_steps
    initial_bc_sampling=getattr(args,'bc_sampling','uniform')
    if args.model:
        meta=load_metadata(args.model)
        demo_hash=meta.get('demo_dataset_sha256')
        initial_bc_steps=meta.get('initial_bc_steps',0)
        initial_bc_sampling=meta.get('initial_bc_sampling','uniform')
        if meta['config']!=env.config:raise ValueError('resume requires identical reference and environment config')
        if meta.get('training_recipe')!=recipe:raise ValueError('resume intervention learning recipe mismatch')
        model=algorithm.load(args.model,env=env,device=args.device)
        if (model.learning_starts!=args.learning_starts or model.batch_size!=args.batch_size or model.buffer_size!=args.capacity):
            raise ValueError('resume requires the saved learning-starts, batch size and replay capacity')
        replay=Path(args.model).with_name('replay.pkl')
        if sha(replay)!=meta['replay_sha256']:raise ValueError('replay changed')
        model.load_replay_buffer(replay)
        if assisted and not isinstance(model.replay_buffer,ScriptedReplayBuffer):
            raise ValueError('resume requires intervention provenance in replay')
        train_seeds=meta['training_seeds']
        env.next_seed=max([args.seed,*[s+1 for s in train_seeds]])
        if args.demos or args.bc_steps:raise ValueError('resume cannot repeat BC; set --bc-steps 0')
    else:
        extra=(dict(replay_buffer_class=ScriptedReplayBuffer,
                    replay_buffer_kwargs=dict(intervention_fraction=args.intervention_fraction),
                    intervention_bc_weight=args.intervention_bc_weight) if assisted else {})
        if 'initial_policy_std' in optional:extra['initial_policy_std']=optional['initial_policy_std']
        if 'entropy_coef' in optional:extra['ent_coef']=optional['entropy_coef']
        if 'target_entropy' in optional:extra['target_entropy']=optional['target_entropy']
        if 'max_policy_std' in optional:extra['max_policy_std']=optional['max_policy_std']
        if 'actor_learning_rate' in optional:extra['actor_learning_rate']=optional['actor_learning_rate']
        model=algorithm('MultiInputPolicy',env,policy_kwargs=dict(net_arch=[256,256]),learning_rate=3e-4,
            buffer_size=args.capacity,learning_starts=args.learning_starts,batch_size=args.batch_size,
            train_freq=1,gradient_steps=1,gamma=.995,seed=args.seed,device=args.device,verbose=1,**extra)
        fingerprint=hashlib.sha256()
        for key,value in sorted(model.actor.state_dict().items()):
            fingerprint.update(key.encode());fingerprint.update(value.detach().cpu().numpy().tobytes())
        write(args.output/'initial_actor.json',dict(seed=args.seed,actor_sha256=fingerprint.hexdigest()))
        if args.demos:
            data,meta=dataset_rows(args.demos,env.schema)
            # Online ownership may differ from offline teacher collection, while
            # the complete observation/reference/physics contract must match.
            def comparable(c):
                value={k:v for k,v in c.items() if k not in ('intervention','target_schedule','reset_distribution')}
                value['schema']={k:v for k,v in c['schema'].items() if k!='reference_input'}
                return value
            if comparable(meta['config'])!=comparable(env.config):raise ValueError('BC reference generation differs')
            used={x['seed'] for x in meta['episodes']}
            train_seeds.extend(used) # Protect validation collection seeds from final evaluation too.
            env.next_seed=max([args.seed,*[s+1 for s in used]])
            cadence=getattr(args,'bc_checkpoint_steps',0)
            validation_data=dataset_rows(args.demos,env.schema,split='val')[0] if cadence else None
            bc_history=[]
            sample_hash=hashlib.sha256();sample_counts={}
            for step in range(args.bc_steps):
                ids=bc_indices(data,args.batch_size,initial_bc_sampling)
                sample_hash.update(np.asarray(ids,dtype='<i8').tobytes())
                if 'stages' in data:
                    for stage,count in zip(*np.unique(data['stages'][ids],return_counts=True)):
                        sample_counts[str(int(stage))]=sample_counts.get(str(int(stage)),0)+int(count)
                obs={k:torch.as_tensor(data[k][ids],device=args.device) for k in ('reference','history')}
                predicted=model.actor(obs,deterministic=True)
                target=torch.as_tensor(data['actions'][ids],device=args.device)
                loss=(predicted-target).square().mean()
                model.actor.optimizer.zero_grad();loss.backward();model.actor.optimizer.step()
                if (step+1)%100==0:print('BC',step+1,float(loss.detach()),flush=True)
                if cadence and ((step+1)%cadence==0 or step+1==args.bc_steps):
                    metrics=dict(bc_updates=step+1,
                        train=bc_action_metrics(model,data,args.batch_size,args.device),
                        val=bc_action_metrics(model,validation_data,args.batch_size,args.device))
                    bc_history.append(metrics);write(args.output/'bc_history.json',bc_history)
                    checkpoint=args.output/'bc_checkpoints'/f'update_{step+1:08d}'
                    checkpoint.mkdir(parents=True,exist_ok=False)
                    save_model(model,env,checkpoint,train_seeds,num_timesteps=0,training_recipe=recipe,
                        demo_dataset_sha256=demo_hash,initial_bc_steps=step+1,initial_bc_sampling=initial_bc_sampling,scope='BC checkpoint before any online training')
                    write(checkpoint/'bc_validation.json',metrics)
                    print('BC_VALIDATION',step+1,metrics['train']['action_mse'],metrics['val']['action_mse'],flush=True)
            write(args.output/'bc_sampling_audit.json',dict(sampling=initial_bc_sampling,updates=args.bc_steps,
                index_sequence_sha256=sample_hash.hexdigest(),sampled_stage_counts=sample_counts))
        elif args.bc_steps:raise ValueError('--bc-steps requires --demos')
    if args.steps==0:
        validation={}
        for split in ('train','val'):
            values,_=dataset_rows(args.demos,env.schema,split=split)
            validation[split]=bc_action_metrics(model,values,args.batch_size,args.device)
        write(args.output/'bc_validation.json',dict(bc_updates=args.bc_steps,splits=validation,scope='offline action fitting; closed-loop evaluation still required'))
        write(args.output/'training_report.json',dict(num_timesteps=0,sac_updates=0,bc_updates=args.bc_steps,
            replay_size=0,scope='BC only; no environment steps or RL updates'))
        save_model(model,env,args.output,train_seeds,num_timesteps=0,training_recipe=recipe,
            demo_dataset_sha256=demo_hash,initial_bc_steps=initial_bc_steps,initial_bc_sampling=initial_bc_sampling,scope='BC-only baseline; no RL or task-success claim')
        return
    summaries=[]
    totals=dict(policy_steps=0,intervention_steps=0,takeover_events=0,handoff_events=0)
    class Audit(BaseCallback):
        def _on_step(self):
            for info in self.locals['infos']:
                # VecEnv may already have reset env; use the transition's seed.
                train_seeds.append(info['episode_seed'])
                if not assisted and info.get('teacher_requests',0):raise RuntimeError('System0 rollout unexpectedly used teacher')
                source=info['action_source']
                if source not in ('policy','scripted_intervention'):raise RuntimeError('invalid online source')
                totals['intervention_steps' if source=='scripted_intervention' else 'policy_steps']+=1
                if info.get('ownership_event')=='takeover':totals['takeover_events']+=1
                if info.get('ownership_event')=='handoff':totals['handoff_events']+=1
                if info.get('terminated') or info.get('truncated'):
                    counts=info['intervention_stats']
                    success=bool(info['is_success'])
                    summaries.append(dict(seed=info['episode_seed'],steps=info['episode_step'],
                        assisted_success=success and counts['intervention_steps']>0,
                        autonomous_success=success and counts['intervention_steps']==0,
                        success=success,failure=info.get('failure'),truncated=bool(info.get('truncated')),
                        intervention_stats=counts,teacher_requests=info.get('teacher_requests',0),
                        socket_pose=info.get('socket_pose'),recovery_completed=info.get('recovery_completed',0)))
                    write(args.output/'training_episodes.json',summaries)
            if self.n_calls%100==0:
                print('S0_PROGRESS',model.num_timesteps,totals,flush=True)
            return True
        def _on_rollout_end(self):
            every=getattr(args,'checkpoint_steps',0)
            if every and model.num_timesteps%every==0:
                checkpoint=args.output/'checkpoints'/f'step_{model.num_timesteps:08d}'
                checkpoint.mkdir(parents=True,exist_ok=False)
                save_model(model,env,checkpoint,train_seeds,num_timesteps=model.num_timesteps,
                    training_recipe=recipe,demo_dataset_sha256=demo_hash,initial_bc_steps=initial_bc_steps,
                    initial_bc_sampling=initial_bc_sampling,
                    scope='intermediate checkpoint after replay insertion, before next gradient update')
    # SB3 seeds the first VecEnv reset explicitly. Keep it aligned with the
    # registered seed sequence rather than replaying the checkpoint's old seed.
    model.set_random_seed(env.next_seed)
    model.learn(args.steps,callback=Audit(),reset_num_timesteps=not bool(args.model))
    summary=dict(episodes=summaries,run_step_counts=totals,
        unfinished_episode=None if env.step_number==0 or env.finished else dict(seed=env.seed_used,steps=env.step_number,stats=env.episode_stats),
        replay=model.replay_buffer.counts() if assisted else dict(total=model.replay_buffer.size()),
        intervention_bc_updates=getattr(model,'intervention_bc_updates',0),sac_updates=model._n_updates,
        num_timesteps=model.num_timesteps,scope='training with scripted assistance; not policy-only evaluation' if assisted else 'policy-only training')
    write(args.output/'training_report.json',summary)
    save_model(model,env,args.output,train_seeds,num_timesteps=model.num_timesteps,training_recipe=recipe,
        scope='training completed; independent evaluation required',demo_dataset_sha256=demo_hash,initial_bc_steps=initial_bc_steps,initial_bc_sampling=initial_bc_sampling)


def evaluation_reset_options(args):
    value=getattr(args,'fixed_socket_pose',None)
    if value is None:return None
    if len(value)!=3 or not np.isfinite(value).all():raise ValueError('finite dx, dy, yaw required')
    return dict(socket_pose=dict(zip(('dx_mm','dy_mm','yaw_deg'),map(float,value))))


def evaluate(args,env):
    if not args.model:raise ValueError('evaluate requires --model')
    meta=load_metadata(args.model)
    if meta['config']['schema']!=env.schema:raise ValueError('evaluation observation/physics schema mismatch')
    cases=episode_cases(args);seeds=[c['seed'] for c in cases]
    if set(seeds)&set(meta['training_seeds']):raise ValueError('evaluation seeds overlap training/BC data')
    if set(seeds)&set(getattr(env.provider.predictor,'used_seeds',[])):
        raise ValueError('evaluation seeds overlap System1 training/validation data')
    if env.intervention!='none':raise ValueError('evaluation must disable intervention')
    algorithm=ScriptedInterventionSAC if meta.get('training_recipe') else SAC
    model=algorithm.load(args.model,device=args.device)
    rows=[]
    reset_options=evaluation_reset_options(args)
    for case in cases:
        seed=case['seed'];options=case_reset_options(case,reset_options)
        obs,info=env.reset(seed=seed,options=options);total=0.;backward=0;last_depth=info['insertion_depth_mm'];max_contact=0.
        initial_pose_audit=info.get('initial_pose')
        rejection=None;terminated=truncated=False
        while True:
            action,_=model.predict(obs,deterministic=True)
            try:
                obs,reward,terminated,truncated,info=env.step(action)
            except RuntimeError as exc:
                # Native IK rejects before setting joint targets or stepping
                # physics. Record the failed attempt separately; no fabricated
                # reward, executed action, or replay transition is created.
                if not str(exc).startswith('IKError:'):raise
                rejection=dict(seed=seed,attempted_step=env.step_number+1,policy_action=action.tolist(),
                               error=str(exc),action_accepted=False)
                with (args.output/'rejected_actions.jsonl').open('a') as stream:
                    stream.write(json.dumps(rejection)+'\n')
                env.finished=True
                break
            total+=reward
            max_contact=max(max_contact,float(info.get('contact_force_mean_N',0.)))
            backward+=int(info['insertion_depth_mm']<last_depth-1e-4);last_depth=info['insertion_depth_mm']
            if info.get('teacher_requests',0):raise RuntimeError('evaluation used teacher')
            if terminated or truncated:break
        row=dict(seed=seed,success=bool(info['is_success']) and rejection is None,steps=env.step_number,reward=total,
            attempted_steps=env.step_number+int(rejection is not None),control_rejection=rejection,
            backward_motion_steps=backward,failure='ik_action_rejected' if rejection else info.get('failure') or ('timeout' if truncated else None),teacher_requests=info.get('teacher_requests',0),
            socket_pose=info.get('socket_pose'),final_depth_mm=info['insertion_depth_mm'],
            lateral_error_mm=info.get('lateral_error_mm'),alignment_angle_deg=float(np.rad2deg(info.get('alignment_angle_rad',0.))),
            max_contact_mean_N=max_contact,initial_pose=initial_pose_audit,case_name=case.get('name'))
        rows.append(row);print(json.dumps(row),flush=True)
        write(args.output/'evaluation.json',dict(cases=rows,successes=sum(x['success'] for x in rows),config=env.config,
            evaluation_reset_options=reset_options,
            source_model_sha256=meta['model_sha256'],training_config=meta['config'],scope='held-out policy-only simulation'))


def evaluate_rule(args,env):
    if env.intervention!='none' or args.system1!='gt':
        raise ValueError('pure-rule comparison requires GT and no secondary intervention gate')
    rows=[]
    reset_options=evaluation_reset_options(args)
    for case in episode_cases(args):
        seed=case['seed'];options=case_reset_options(case,reset_options)
        obs,info=env.reset(seed=seed,options=options);total=0.
        while True:
            action,audit=env.client.teacher()
            obs,reward,term,trunc,info=env.step(action,source='scripted_demonstration');total+=reward
            if term or trunc:break
        row=dict(seed=seed,success=bool(info['is_success']),steps=env.step_number,reward=total,
            failure=info.get('failure') or ('timeout' if trunc else None),teacher_requests=info.get('teacher_requests',0),
            socket_pose=info.get('socket_pose'),final_depth_mm=info['insertion_depth_mm'],
            lateral_error_mm=info.get('lateral_error_mm'),alignment_angle_deg=float(np.rad2deg(info.get('alignment_angle_rad',0.))))
        rows.append(row);print(json.dumps(row),flush=True)
        write(args.output/'rule_evaluation.json',dict(cases=rows,successes=sum(x['success'] for x in rows),config=env.config,
            evaluation_reset_options=reset_options,
            scope='privileged pure-rule baseline; no learned policy, no training dataset produced'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['collect','train-s0','evaluate','evaluate-rule','train-s1'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--socket',type=Path);p.add_argument('--transfer',type=Path)
    p.add_argument('--system1',choices=['gt','noisy','learned'],default='gt')
    p.add_argument('--system1-model',type=Path)
    p.add_argument('--points',type=int,default=8);p.add_argument('--spacing-mm',type=float,default=.5)
    p.add_argument('--reference-input',choices=['path','goal-only'],default='path')
    p.add_argument('--target-schedule',type=Path,help='Training-only balanced target list; index = episode seed modulo list length')
    p.add_argument('--reset-distribution',type=Path,help='Training-only seeded target and initial-gripper distribution; bounds recorded in model config')
    p.add_argument('--episode-plan',type=Path,help='Explicit collection/evaluation seeds, target poses and collection splits')
    p.add_argument('--update-steps',type=int,default=5);p.add_argument('--delay-steps',type=int,default=0)
    p.add_argument('--noise-mm',type=float,default=0.);p.add_argument('--noise-deg',type=float,default=0.)
    p.add_argument('--bias-mm',type=float,default=0.);p.add_argument('--bias-deg',type=float,default=0.)
    p.add_argument('--contact',choices=['none','wrist-wrench'],default='wrist-wrench')
    p.add_argument('--intervention',choices=['none','scripted'],default='none',help='Training-only rule takeover; legacy default is none')
    p.add_argument('--intervention-fraction',type=float,default=.5)
    p.add_argument('--intervention-bc-weight',type=float,default=1.)
    p.add_argument('--initial-policy-std',type=float,help='Fresh scripted SAC Gaussian std; omitted preserves the legacy initialization')
    p.add_argument('--entropy-coef',help='Scripted SAC entropy coefficient, e.g. auto_0.01')
    p.add_argument('--target-entropy',type=float,help='Explicit scripted SAC entropy target')
    p.add_argument('--max-policy-std',type=float,help='Optional learned Gaussian standard-deviation ceiling, before tanh')
    p.add_argument('--actor-learning-rate',type=float,help='Online actor LR; offline BC retains the base learning rate')
    p.add_argument('--seed',type=int,default=100000);p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--fixed-socket-pose',type=float,nargs=3,metavar=('DX_MM','DY_MM','YAW_DEG'),
                   help='Evaluation-only fixed target within the registered worker range')
    p.add_argument('--device',default='cpu',choices=['cpu','cuda']);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--learning-starts',type=int,default=100)
    p.add_argument('--capacity',type=int,default=10000);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--bc-steps',type=int,default=0);p.add_argument('--demos',type=Path);p.add_argument('--model',type=Path)
    p.add_argument('--bc-checkpoint-steps',type=int,default=0,help='BC validation/checkpoint interval; 0 keeps legacy behavior')
    p.add_argument('--bc-sampling',choices=['uniform','phase-balanced'],default='uniform')
    p.add_argument('--checkpoint-steps',type=int,default=1000,help='Intermediate model/replay interval; 0 disables')
    p.add_argument('--dataset',type=Path);p.add_argument('--epochs',type=int,default=20)
    args=p.parse_args()
    if args.intervention!='none' and args.command!='train-s0':p.error('--intervention is only allowed for train-s0')
    if args.target_schedule and args.command!='train-s0':p.error('--target-schedule is training-only')
    if args.reset_distribution and args.command!='train-s0':p.error('--reset-distribution is training-only')
    if args.reset_distribution and args.target_schedule:p.error('choose a reset distribution or target schedule')
    if args.episode_plan and args.command not in ('collect','evaluate','evaluate-rule'):p.error('--episode-plan is collection/evaluation-only')
    if args.episode_plan and args.fixed_socket_pose is not None:p.error('choose an episode plan or a fixed pose')
    if args.fixed_socket_pose is not None and args.command not in ('evaluate','evaluate-rule'):p.error('--fixed-socket-pose is evaluation-only')
    if args.fixed_socket_pose is not None and not np.isfinite(args.fixed_socket_pose).all():p.error('finite fixed socket pose required')
    if not np.isfinite(args.intervention_fraction) or not 0<=args.intervention_fraction<=1:p.error('intervention fraction must be in [0,1]')
    if not np.isfinite(args.intervention_bc_weight) or args.intervention_bc_weight<0:p.error('intervention BC weight must be nonnegative')
    if args.checkpoint_steps<0:p.error('checkpoint interval must be nonnegative')
    if args.bc_checkpoint_steps<0:p.error('BC checkpoint interval must be nonnegative')
    if args.initial_policy_std is not None and (not np.isfinite(args.initial_policy_std) or not 0<args.initial_policy_std<=1):p.error('initial std must be in (0,1]')
    if args.target_entropy is not None and not np.isfinite(args.target_entropy):p.error('finite target entropy required')
    if args.threads<1 or args.episodes<1 or args.batch_size<1 or args.capacity<args.batch_size or args.learning_starts<0:p.error('invalid counts')
    torch.set_num_threads(args.threads)
    if args.command=='train-s1':
        if not args.dataset:p.error('train-s1 requires --dataset')
        train_system1(args.dataset,args.output,epochs=args.epochs,batch_size=args.batch_size,seed=args.seed,device=args.device)
        return
    if not args.socket or not args.transfer:p.error('Isaac commands require --socket and --transfer')
    args.output.mkdir(parents=True,exist_ok=False)
    env=new_env(args,args.output/'trace.jsonl')
    try:
        write(args.output/'config.json',env.config)
        {'collect':collect,'train-s0':train_s0,'evaluate':evaluate,'evaluate-rule':evaluate_rule}[args.command](args,env)
    finally:env.close()


if __name__=='__main__':main()
