"""Small, auditable Isaac rule-feedback BC/SAC study using OMI's actual learner."""
import argparse,hashlib,json,random,shutil,time
from pathlib import Path
import numpy as np
import torch

from omi_hil_rl.hil.exchange import EpisodeSpool,atomic_json,atomic_torch,publish,owner_lock
from omi_hil_rl.hil.observation_storage import FrameWriter
from omi_hil_rl.hil.networks import Actor,SAC,VERSION,load_actor
from .isaac_client import IsaacClient,make_contract
from .isaac_intervention import Gate
from .shapeforge_config import visual_recipe,sha256
from .shapeforge_train import action_from_actor,image_use_probe
from .scripted_demonstrations import ScriptedDemonstrations,mixed_batch
from .transition_replay import TransitionReplay,CONTRACT_KEYS
from stable_baselines3.common.type_aliases import DictReplayBufferSamples


def settings(root):
    protocol=json.loads((root/'protocol.json').read_text());contract=json.loads((root/'contract.json').read_text())
    return protocol,contract


def client(p,c):return IsaacClient(p['socket'],c['config']['transfer_sha256'],c.get('execution_config'))


def same_state(left,right):
    if isinstance(left,torch.Tensor):return isinstance(right,torch.Tensor) and torch.equal(left.cpu(),right.cpu())
    if isinstance(left,dict):return isinstance(right,dict) and left.keys()==right.keys() and all(same_state(left[k],right[k]) for k in left)
    if isinstance(left,(list,tuple)):return isinstance(right,type(left)) and len(left)==len(right) and all(same_state(a,b) for a,b in zip(left,right))
    return left==right


def initialize(a):
    a.run.mkdir(parents=True,exist_ok=False)
    env=IsaacClient(a.socket)
    try:contract=make_contract(a.transfer,env.metadata,a.max_steps)
    finally:env.close()
    p=dict(socket=str(a.socket),transfer=str(a.transfer.resolve()),pretrained=str(a.pretrained.resolve()),pretrained_sha256=sha256(a.pretrained),
        max_steps=a.max_steps,training_seeds=[500,501],validation_seeds=[520],test_seeds=[700,701],rl_seeds=[1000,1001,1002],
        bc_steps=1000,bc_batch=64,batch=16,capacity=2048,critic_warmup=32,updates_per_episode=64,
        gamma=.995,bc_weight=10.,actor_learning_rate=1e-5,feedback='privileged rule takeover; not human operator',
        teacher_guard='initial alignment then error/force/stall hysteresis; only during collection/training',
        evaluation='deterministic policy only; no teacher queries; force>10N fails; max_steps unchanged',
        stage='small end-to-end pipeline study, not a claim of converged policy or real-robot transfer')
    if a.preset=='smooth-retrain':
        p.update(preset=a.preset,training_seeds=list(range(500,508)),validation_seeds=list(range(520,524)),
            demonstration_targets={'training':4,'validation':2},test_seeds=[700,701,702,703],
            rl_seeds=list(range(1000,1006)),bc_steps=3000,capacity=4096,critic_warmup=128,updates_per_episode=256,
            stage='exploratory retraining on unqualified smooth-contact candidate; user authorized; no change to guards',
            prior_run='/data/omi_runtime/runs/isaac_rl_20261122',
            comparison='BC and RL use same current scene and held-out seeds; prior scene results are historical, not causal ablation')
    if a.preset=='staged-retrain':
        if not contract.get('recovery_controller'):
            raise ValueError('staged retraining requires the online recovery execution contract')
        p.update(preset=a.preset,training_seeds=[1100,1101,1102,1103],validation_seeds=[1120,1121],
            demonstration_targets={'training':2,'validation':1},test_seeds=[1700,1701],
            rl_seeds=[1800,1801,1802],bc_steps=3000,capacity=4096,critic_warmup=128,updates_per_episode=256,
            comparison='small staged-contact trial; BC/RL share held-out initial states; RL has extra online data; not an equal-data algorithm ablation',
            evaluation_selection='final RL checkpoint fixed in advance; no test-based model selection')
    if a.preset=='diverse-50':
        if not contract.get('execution_config',{}).get('entry_guidance'):
            raise ValueError('diverse demonstrations require the strict entry execution contract')
        p.update(preset=a.preset,training_seeds=[20000+i+j*100000 for j in range(3) for i in range(40)],
            validation_seeds=[40000+i+j*100000 for j in range(3) for i in range(10)],
            test_seeds=list(range(60000,60008)),rl_seeds=list(range(70000,70006)),
            demonstration_targets={'training':40,'validation':10},scenario_collection=True,
            bc_steps=12000,capacity=8192,critic_warmup=128,updates_per_episode=256,
            bc_gate={'validation_successes':8,'validation_total':10,'recovery_successes':1,'recovery_total':2},
            comparison='diverse rule data; setup commands masked from BC; held-out scenarios fixed; not a causal ablation',
            evaluation_selection='validation selects BC and determines whether RL starts; held-out tests never select models')
    if contract.get('task_assessment'):
        p.update(evaluation=contract['evaluation'],
            stage='staged-contact experiment; privileged rule feedback; no real-robot transfer claim')
        if contract.get('recovery_controller'):
            p['teacher_guard']='initial alignment; task recovery signal; hold through retreat/alignment/qualified reentry; bounded retries'
            p['intervention_contract']=contract['intervention_contract']
    atomic_json(a.run/'protocol.json',p);atomic_json(a.run/'contract.json',contract)
    torch.manual_seed(7);recipe=visual_recipe(a.pretrained);recipe['environment']='shapeforge-isaac'
    actor=Actor(recipe);actor.encoder.initialize_pretrained(torch.load(a.pretrained,map_location='cpu',weights_only=True));actor.encoder.requires_grad_(False)
    atomic_torch(a.run/'initial_actor.pt',dict(version=VERSION,recipe=recipe,contract=contract,updates=0,actor=actor.state_dict()))
    snapshots=a.run/'source_snapshot';snapshots.mkdir()
    files=[Path(__file__),Path(__file__).with_name('isaac_client.py'),Path(__file__).with_name('isaac_intervention.py'),Path(__file__).with_name('sim_feedback_contract.py'),Path(__file__).with_name('transition_replay.py')]
    for f in files:shutil.copy2(f,snapshots/f.name)
    atomic_json(a.run/'source_hashes.json',{str(f):sha256(f) for f in files})
    print('INITIALIZED',a.run,flush=True)


def record_info(ep,step,source,action,old_info,info,audit,version):
    return dict(episode=ep,step=step,action_source=source,executed_action=action,is_success=info['is_success'],
        command_status='accepted_isaac_servo_target',observation_time_ns=old_info['simulation_time_ns'],
        next_observation_time_ns=info['simulation_time_ns'],policy_version=version,command_audit=audit)


def collect(a):
    p,c=settings(a.run)
    if p.get('scenario_collection'):raise ValueError('use isaac_diverse_demonstrations for scenario-aware collection')
    out=a.run/'demonstrations';out.mkdir(exist_ok=False);(out/'frames').mkdir();env=client(p,c);episodes=[];attempts=[]
    try:
        for split,seeds in [('training',p['training_seeds']),('validation',p['validation_seeds'])]:
            target=p.get('demonstration_targets',{}).get(split,len(seeds))
            for seed in seeds:
                if sum(e['split']==split for e in episodes)>=target:break
                obs,info=env.reset(seed);ep=f'rule_{seed:06d}'
                spool=EpisodeSpool(out,ep,c,origin='scripted_demo',policy_version=-1,frame_writer=FrameWriter(out/'frames'/ep))
                trace=[]
                for step in range(p['max_steps']):
                    action,audit=env.teacher();nxt,reward,term,trunc,after=env.step(action)
                    np.testing.assert_array_equal(obs['rgb'][1:],nxt['rgb'][:-1]);np.testing.assert_array_equal(obs['wrist_rgb'][1:],nxt['wrist_rgb'][:-1])
                    assert not nxt['state'].any() and not nxt['tactile'].any()
                    spool.append(obs,nxt,reward,term,trunc,record_info(ep,step,'scripted',action,info,after,audit,-1))
                    trace.append(after);obs,info=nxt,after
                    if step%50==0:print('DEMO_STEP',seed,step,info['insertion_depth_mm'],flush=True)
                    if term or trunc:break
                success=bool(info['is_success']);spool.finish(success);atomic_json(spool.directory/'trace.json',trace)
                row=dict(episode=ep,split=split,seed=seed,success=success,steps=spool.count,
                    failure=info.get('failure') or ('timeout' if info['truncated'] else None));attempts.append(row)
                if success:episodes.append(dict(row,ready_sha256=sha256(spool.directory/'ready.json'),sample_sha256=[sha256(spool.directory/f'{i:06d}.npz') for i in range(spool.count)]))
                atomic_json(out/'dataset.json',dict(version='shapeforge-scripted-demonstrations-v1',contract=c,episodes=episodes,attempts=attempts,source='privileged rule, not human',final_test_seeds_not_used_for_demonstrations=p['test_seeds']))
                print('DEMO_DONE',row,flush=True)
        targets=p.get('demonstration_targets',{'training':len(p['training_seeds']),'validation':len(p['validation_seeds'])})
        if any(sum(e['split']==split for e in episodes)!=count for split,count in targets.items()):
            raise RuntimeError('teacher qualification failed; do not train from failed demos')
    finally:env.close()


def train_bc(a):
    p,c=settings(a.run);out=a.run/'bc';out.mkdir(exist_ok=False);device=a.device
    train=ScriptedDemonstrations(a.run/'demonstrations',c,lazy=True);val=ScriptedDemonstrations(a.run/'demonstrations',c,split='validation',lazy=True)
    actor,_,recipe=load_actor(a.run/'initial_actor.pt',c,device);actor.encoder.requires_grad_(False);actor.eval()
    def features(data):
        chunks=[];targets=[]
        with torch.inference_mode():
            for start in range(0,len(data),8):
                batch=data.batch(range(start,min(start+8,len(data))))
                chunks.append(actor.encoder({k:v.to(device) for k,v in batch.observations.items()}).clone())
                targets.append(batch.actions.to(device))
        return torch.cat(chunks).detach().clone(),torch.cat(targets).detach().clone()
    x,y=features(train);vx,vy=features(val);weights=torch.tensor([1,1,1,10,10,10],device=device)
    optimizer=torch.optim.Adam(actor.head.parameters(),lr=3e-4);torch.manual_seed(11);history=[];best=float('inf')
    for step in range(1,p['bc_steps']+1):
        ids=torch.randint(len(x),(p['bc_batch'],),device=device);raw=actor.head(x[ids])[:,:6]
        loss=((raw-torch.atanh(y[ids].clamp(-.999,.999))).square()*weights).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(actor.head.parameters(),5.,error_if_nonfinite=True);optimizer.step()
        if step==1 or step%100==0:
            with torch.no_grad():score=float(((actor.head(vx)[:,:6].tanh()-vy).square()*weights).mean())
            history.append(dict(step=step,train_loss=float(loss.detach()),validation_weighted_mse=score));print('BC',history[-1],flush=True)
            if score<best:
                best=score;atomic_torch(out/'actor.pt',dict(version=VERSION,recipe=recipe,contract=c,updates=0,bc_steps=step,actor=actor.state_dict()))
    state=torch.load(out/'actor.pt',map_location=device,weights_only=True);actor.load_state_dict(state['actor'])
    with torch.no_grad():actor.head[-1].weight[6:].zero_();actor.head[-1].bias[6:].fill_(np.log(.03))
    state['actor']=actor.state_dict();atomic_torch(out/'actor.pt',state)
    probe=image_use_probe(actor,train.records[0]['observation'],device)
    atomic_json(out/'report.json',dict(history=history,selected_step=state['bc_steps'],training_episodes=train.episode_ids,
        validation_episodes=val.episode_ids,encoder_frozen=True,training_samples=len(train),validation_samples=len(val),image_use=probe))


def correction_batch(replay,count):
    """Sample only recorded rule-takeover actions, retaining their actual outcomes."""
    buffer=replay.buffer
    with buffer._lock:
        candidates=np.flatnonzero(buffer._arrays['transition_action_source'][:buffer.size()]==b'scripted_intervention')
        if not len(candidates):return None
        ids=np.random.choice(candidates,count,replace=True)
        return DictReplayBufferSamples(
            observations={k:torch.from_numpy(v[ids,0].copy()) for k,v in buffer.observations.items()},
            next_observations={k:torch.from_numpy(v[ids,0].copy()) for k,v in buffer.next_observations.items()},
            actions=torch.from_numpy(buffer.actions[ids,0].copy()),rewards=torch.from_numpy(buffer.rewards[ids,0,None].copy()),
            dones=torch.from_numpy((buffer.dones[ids,0]*(1-buffer.timeouts[ids,0]))[:,None].copy()))


def train_rl(a):
    p,c=settings(a.run);out=a.run/'rl';out.mkdir(exist_ok=a.resume);device=a.device
    (out/'frames').mkdir(exist_ok=a.resume)
    history=json.loads((out/'history.json').read_text()) if a.resume else []
    if a.resume:
        state=torch.load(out/'learner.pt',map_location=device,weights_only=True);agent=SAC.restore(state,device=device,expected_contract=c)
        checks={name:same_state(getattr(agent,name).state_dict(),state[name]) for name in ['actor','critic','target','actor_optimizer','critic_optimizer','alpha_optimizer']}
        assert all(checks.values()),checks
        atomic_json(out/f'resume_{len(history):02d}.json',dict(from_updates=state['updates'],actor_exact_reload=checks['actor'],state_exact_reload=checks))
    else:
        state=torch.load(a.run/'bc/actor.pt',map_location=device,weights_only=True)
        agent=SAC(state['recipe'],c,device=device,freeze_encoder=True,critic_warmup_updates=p['critic_warmup'],bc_weight=p['bc_weight'],actor_learning_rate=p['actor_learning_rate'],gamma=p['gamma'])
        agent.initialize_bc(state,provenance=dict(source='scripted',bc_sha256=sha256(a.run/'bc/actor.pt')))
    data=ScriptedDemonstrations(a.run/'demonstrations',c,lazy=True);env=client(p,c)
    replay=TransitionReplay.reopen(out/'replay',expected_contract=c,prefetch=False) if a.resume else TransitionReplay(out/'replay',c,p['capacity'],prefetch=False)
    if not a.resume:np.random.seed(19);torch.manual_seed(19)
    metrics_history=json.loads((out/'metrics.json').read_text()) if a.resume else []
    try:
        while agent.updates<p['critic_warmup']:
            metrics_history.append(agent.update(data.sample(p['batch']),demonstration_batch=data.sample(p['batch'])))
        for number in range(len(history),a.episodes):
            seed=p['rl_seeds'][number];obs,info=env.reset(seed);gate=Gate();ep=f'online_{number:04d}_{time.time_ns()}';version=agent.updates
            spool=EpisodeSpool(out,ep,c,policy_version=version,frame_writer=FrameWriter(out/'frames'/ep));takeovers=0;trace=[]
            before_actor={k:v.detach().cpu().clone() for k,v in agent.actor.head.state_dict().items()}
            for step in range(p['max_steps']):
                proposal=agent.act(obs,False);action,source,audit=gate.choose(env,info,proposal)
                nxt,reward,term,trunc,after=env.step(action);np.testing.assert_array_equal(action,np.asarray(after['executed_action'],np.float32))
                audit.update(policy_action=proposal.tolist(),executed_action=action.tolist(),contact_force_N=after['contact_force_N'],policy_version=version)
                spool.append(obs,nxt,reward,term,trunc,record_info(ep,step,source,action,info,after,audit,version))
                record={k:c[k] for k in CONTRACT_KEYS};record.update(episode=ep,step=step,action_source=source,executed_action=action,
                    observation=obs,next_observation=nxt,reward=float(reward),terminated=term,truncated=trunc,
                    observation_time_ns=info['simulation_time_ns'],next_observation_time_ns=after['simulation_time_ns'],episode_success=after['is_success'])
                replay.append(record);takeovers+=source=='scripted_intervention';trace.append(dict(after,source=source,policy_action=proposal.tolist()))
                obs,info=nxt,after
                if step%50==0:print('RL_STEP',number,step,source,info['insertion_depth_mm'],flush=True)
                if term or trunc:break
            spool.finish(True);atomic_json(spool.directory/'trace.json',trace)
            updates_before=agent.updates
            for _ in range(p['updates_per_episode']):
                correction=correction_batch(replay,p['batch']//4)
                demo=data.sample(p['batch']//2) if correction is None else mixed_batch(data.sample(p['batch']//4),correction)
                batch=mixed_batch(replay.buffer.sample(p['batch']//2),demo)
                metrics=agent.update(batch,demonstration_batch=demo);metrics_history.append(metrics)
            drift=max(float((v.detach().cpu()-before_actor[k]).abs().max()) for k,v in agent.actor.head.state_dict().items())
            assert drift>0,'actor head did not update'
            row=dict(episode=number+1,seed=seed,steps=spool.count,assisted_success=bool(info['is_success']),intervention_steps=takeovers,
                policy_steps=spool.count-takeovers,policy_version_used=version,updates_before=updates_before,updates_after=agent.updates,
                actor_parameter_max_change=drift,final_depth_mm=info['insertion_depth_mm'])
            history.append(row);replay.buffer.checkpoint();publish(out,agent);atomic_json(out/'history.json',history)
            atomic_json(out/'metrics.json',metrics_history);atomic_json(out/'replay_report.json',replay.report());print('RL_EPISODE',row,flush=True)
        atomic_json(out/'report.json',dict(episodes=history,updates=agent.updates,rule_actions=sum(x['intervention_steps'] for x in history),human_actions=0,
            policy_actions=sum(x['policy_steps'] for x in history),evaluation_success_not_implied=True))
    finally:replay.close();env.close()


def evaluate(a):
    p,c=settings(a.run)
    if p.get('scenario_collection'):raise ValueError('use scenario-aware evaluation for this protocol')
    out=a.run/f'evaluation_{a.kind}';out.mkdir(exist_ok=False)
    checkpoint=a.run/('bc/actor.pt' if a.kind=='bc' else 'rl/actor.pt');actor,version,_=load_actor(checkpoint,c,a.device);env=client(p,c);cases=[]
    try:
        for seed in p['test_seeds']:
            obs,info=env.reset(seed);rows=[];frames=[]
            for step in range(p['max_steps']):
                action=action_from_actor(actor,obs,a.device,True);obs,reward,term,trunc,info=env.step(action)
                assert info['teacher_requests']==0,'evaluation used a teacher'
                np.testing.assert_array_equal(action,np.asarray(info['executed_action'],np.float32))
                rows.append(dict(info,action=action.tolist(),reward=reward))
                frames.append(np.concatenate([obs['rgb'][-1].transpose(1,2,0),obs['wrist_rgb'][-1].transpose(1,2,0)],axis=1))
                if term or trunc:break
            case=dict(seed=seed,steps=len(rows),is_success=bool(info['is_success']),depth_mm=info['insertion_depth_mm'],failure=info['failure'],teacher_requests=info['teacher_requests'],max_control_force_N=max(x['contact_force_N'] for x in rows))
            case.update(terminated=term,truncated=trunc,failure=info['failure'] or ('timeout' if trunc else None),
                max_substep_force_N=max(x['step_peak_contact_force_N'] for x in rows),
                max_point_penetration_mm=max(x['step_peak_penetration_mm'] for x in rows))
            cases.append(case);atomic_json(out/f'trace_{seed}.json',rows)
            import imageio.v2 as imageio
            imageio.mimsave(out/f'policy_{seed}.gif',frames,duration=100,loop=0)
            atomic_json(out/'report.json',dict(cases=cases,success_rate=sum(x['is_success'] for x in cases)/len(cases),policy_version=version,
                deterministic=True,teacher_enabled=False,replay_written=False,checkpoint_sha256=sha256(checkpoint)))
            print('EVAL',a.kind,case,flush=True)
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['init','collect','bc','rl','evaluate'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--socket',type=Path);p.add_argument('--transfer',type=Path)
    p.add_argument('--pretrained',type=Path);p.add_argument('--max-steps',type=int,default=350);p.add_argument('--device',default='cuda')
    p.add_argument('--episodes',type=int,default=2);p.add_argument('--resume',action='store_true');p.add_argument('--kind',choices=['bc','rl'])
    p.add_argument('--preset',choices=['pilot','smooth-retrain','staged-retrain','diverse-50'],default='pilot')
    a=p.parse_args();torch.set_num_threads(4)
    if a.command=='init':initialize(a)
    else:
        with owner_lock(a.run,'isaac_study'):
            snapshot=a.run/'stage_sources'/f'{a.command}_{time.time_ns()}';snapshot.mkdir(parents=True)
            for name in ['isaac_rule_feedback.py','isaac_client.py','isaac_intervention.py','sim_feedback_contract.py','transition_replay.py','scripted_demonstrations.py']:
                path=Path(__file__).with_name(name);shutil.copy2(path,snapshot/name)
            {'collect':collect,'bc':train_bc,'rl':train_rl,'evaluate':evaluate}[a.command](a)

if __name__=='__main__':main()
