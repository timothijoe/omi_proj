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
        env=HierarchicalEnv(client,args.transfer,reference,predictor,args.contact,args.seed,trace)
    except BaseException:
        client.close();raise
    return env


def dataset_rows(directory, schema, split='train'):
    directory=Path(directory);meta=json.loads((directory/'dataset.json').read_text())
    if meta['schema']!=schema: raise ValueError('demonstration schema/execution mismatch')
    # Observations contain the historical reference, not a newly generated plan.
    rows=[]
    for ep in meta['episodes']:
        if ep['split']!=split or not ep['success']:continue
        f=directory/ep['file']
        if sha(f)!=ep['sha256']: raise ValueError('demonstration mutated')
        with np.load(f,allow_pickle=False) as data:
            rows.append({k:data[k].copy() for k in ('reference','history','actions')})
    if not rows: raise ValueError('no successful training demonstrations')
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},meta


def collect(args,env):
    rows=[]
    if args.episodes<2:raise ValueError('collect at least two episodes for train/val split')
    for i in range(args.episodes):
        seed=args.seed+i;obs,info=env.reset(seed=seed)
        buffers={k:[] for k in ('reference','history','actions','images','labels')}
        while True:
            # Labels are saved separately; only GT/noisy providers can access truth.
            buffers['images'].append(image_input(env.images))
            buffers['labels'].append(pose_label(env.current,socket_pose(env.info,env.provider.manifest)))
            for k in ('reference','history'):buffers[k].append(obs[k].copy())
            action,_=env.client.teacher();buffers['actions'].append(action)
            obs,reward,terminated,truncated,info=env.step(action)
            if terminated or truncated:break
        file=f'episode_{seed}.npz'
        np.savez_compressed(args.output/file,**{k:np.stack(v) for k,v in buffers.items()})
        row=dict(seed=seed,file=file,sha256=sha(args.output/file),split='val' if i==args.episodes-1 else 'train',
            success=bool(info['is_success']),steps=len(buffers['actions']),source='privileged scripted teacher; not policy or human')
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


def train_s0(args,env):
    if args.steps<1 or args.bc_steps<0:raise ValueError('invalid training budget')
    train_seeds=[]
    if args.model:
        meta=load_metadata(args.model)
        if meta['config']!=env.config:raise ValueError('resume requires identical reference and environment config')
        model=SAC.load(args.model,env=env,device=args.device)
        replay=Path(args.model).with_name('replay.pkl')
        if sha(replay)!=meta['replay_sha256']:raise ValueError('replay changed')
        model.load_replay_buffer(replay)
        train_seeds=meta['training_seeds']
        env.next_seed=max([args.seed,*[s+1 for s in train_seeds]])
        if args.demos or args.bc_steps:raise ValueError('resume cannot repeat BC; set --bc-steps 0')
    else:
        model=SAC('MultiInputPolicy',env,policy_kwargs=dict(net_arch=[256,256]),learning_rate=3e-4,
            buffer_size=args.capacity,learning_starts=args.learning_starts,batch_size=args.batch_size,
            train_freq=1,gradient_steps=1,gamma=.995,seed=args.seed,device=args.device,verbose=1)
        if args.demos:
            data,meta=dataset_rows(args.demos,env.schema)
            if meta['config']!=env.config:raise ValueError('BC reference generation differs')
            used={x['seed'] for x in meta['episodes']}
            train_seeds.extend(used) # Protect validation collection seeds from final evaluation too.
            env.next_seed=max([args.seed,*[s+1 for s in used]])
            for step in range(args.bc_steps):
                ids=np.random.randint(len(data['actions']),size=args.batch_size)
                obs={k:torch.as_tensor(data[k][ids],device=args.device) for k in ('reference','history')}
                predicted=model.actor(obs,deterministic=True)
                target=torch.as_tensor(data['actions'][ids],device=args.device)
                loss=(predicted-target).square().mean()
                model.actor.optimizer.zero_grad();loss.backward();model.actor.optimizer.step()
                if (step+1)%100==0:print('BC',step+1,float(loss.detach()),flush=True)
        elif args.bc_steps:raise ValueError('--bc-steps requires --demos')
    class Audit(BaseCallback):
        def _on_step(self):
            train_seeds.append(env.seed_used)
            for info in self.locals['infos']:
                if info.get('teacher_requests',0):raise RuntimeError('System0 rollout unexpectedly used teacher')
            return True
    # SB3 seeds the first VecEnv reset explicitly. Keep it aligned with the
    # registered seed sequence rather than replaying the checkpoint's old seed.
    model.set_random_seed(env.next_seed)
    model.learn(args.steps,callback=Audit(),reset_num_timesteps=not bool(args.model))
    save_model(model,env,args.output,train_seeds,num_timesteps=model.num_timesteps,
        scope='training completed; independent evaluation required',demo_dataset_sha256=sha(Path(args.demos)/'dataset.json') if args.demos else None)


def evaluate(args,env):
    if not args.model:raise ValueError('evaluate requires --model')
    meta=load_metadata(args.model)
    if meta['config']['schema']!=env.schema:raise ValueError('evaluation observation/physics schema mismatch')
    seeds=list(range(args.seed,args.seed+args.episodes))
    if set(seeds)&set(meta['training_seeds']):raise ValueError('evaluation seeds overlap training/BC data')
    if set(seeds)&set(getattr(env.provider.predictor,'used_seeds',[])):
        raise ValueError('evaluation seeds overlap System1 training/validation data')
    model=SAC.load(args.model,device=args.device)
    rows=[]
    for seed in seeds:
        obs,info=env.reset(seed=seed);total=0.;backward=0;last_depth=info['insertion_depth_mm']
        while True:
            action,_=model.predict(obs,deterministic=True)
            obs,reward,terminated,truncated,info=env.step(action);total+=reward
            backward+=int(info['insertion_depth_mm']<last_depth-1e-4);last_depth=info['insertion_depth_mm']
            if info.get('teacher_requests',0):raise RuntimeError('evaluation used teacher')
            if terminated or truncated:break
        row=dict(seed=seed,success=bool(info['is_success']),steps=env.step_number,reward=total,
            backward_motion_steps=backward,failure=info.get('failure'),teacher_requests=info.get('teacher_requests',0))
        rows.append(row);print(json.dumps(row),flush=True)
        write(args.output/'evaluation.json',dict(cases=rows,successes=sum(x['success'] for x in rows),config=env.config,
            source_model_sha256=meta['model_sha256'],training_config=meta['config'],scope='held-out policy-only simulation'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['collect','train-s0','evaluate','train-s1'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--socket',type=Path);p.add_argument('--transfer',type=Path)
    p.add_argument('--system1',choices=['gt','noisy','learned'],default='gt')
    p.add_argument('--system1-model',type=Path)
    p.add_argument('--points',type=int,default=8);p.add_argument('--spacing-mm',type=float,default=.5)
    p.add_argument('--update-steps',type=int,default=5);p.add_argument('--delay-steps',type=int,default=0)
    p.add_argument('--noise-mm',type=float,default=0.);p.add_argument('--noise-deg',type=float,default=0.)
    p.add_argument('--bias-mm',type=float,default=0.);p.add_argument('--bias-deg',type=float,default=0.)
    p.add_argument('--contact',choices=['none','wrist-wrench'],default='wrist-wrench')
    p.add_argument('--seed',type=int,default=100000);p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda']);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--learning-starts',type=int,default=100)
    p.add_argument('--capacity',type=int,default=10000);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--bc-steps',type=int,default=0);p.add_argument('--demos',type=Path);p.add_argument('--model',type=Path)
    p.add_argument('--dataset',type=Path);p.add_argument('--epochs',type=int,default=20)
    args=p.parse_args()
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
        {'collect':collect,'train-s0':train_s0,'evaluate':evaluate}[args.command](args,env)
    finally:env.close()


if __name__=='__main__':main()
