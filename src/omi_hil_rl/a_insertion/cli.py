"""Offline first A-frame RL tools. This module cannot publish robot commands."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .learning import Learner
from .replay import Episode,Replay,OBS_KEYS
from .data import load_episode,save_episode,fit_normalization,cache_visual_features
from .session import Reward


def synthetic_episode(cfg,*,seed=0,n=8,timeout=False):
    """Software fixture, NOT a robot simulator or evidence of insertion performance."""
    rng=np.random.default_rng(seed)
    obs=dict(rgb=rng.integers(0,256,(n+1,3,3,cfg.image_size,cfg.image_size),dtype=np.uint8),
             state=rng.normal(0,.2,(n+1,cfg.history,cfg.state_dim)).astype(np.float32),
             state_mask=np.ones((n+1,cfg.history,cfg.state_dim),bool),
             tactile=rng.normal(0,.1,(n+1,2,cfg.tactile_channels,*cfg.tactile_hw)).astype(np.float32),
             tactile_mask=np.ones((n+1,2,cfg.tactile_channels),bool))
    # Declared missing depth; do not invent valid depth or calibrated finger force.
    obs['tactile_mask'][:,:,-1]=False
    end=np.zeros(n,bool);end[-1]=True
    return Episode(obs,np.tanh(obs['state'][:-1,-1,:6]).astype(np.float32),np.r_[np.zeros(n-1),0 if timeout else 10].astype(np.float32),
                   np.zeros(n,bool) if timeout else end,end if timeout else np.zeros(n,bool),np.ones(n,bool),
                   dict(episode_id=f'synthetic-{seed}',source='SYNTHETIC_SOFTWARE_TEST',contract=cfg.fingerprint,
                        reward_version=Reward(cfg).version,grasp_version=0,calibration_version='synthetic',success=not timeout,outcome='timeout' if timeout else 'success',
                        timestamps_ns=(np.arange(n+1)*100_000_000+1_000_000_000).tolist()))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--config',type=Path);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('inspect')
    smoke=sub.add_parser('smoke');smoke.add_argument('--output',type=Path,required=True);smoke.add_argument('--device',default='cpu');smoke.add_argument('--backbone',type=Path);smoke.add_argument('--synthetic-vision',action='store_true')
    train=sub.add_parser('train-bc');train.add_argument('--episodes',type=Path,required=True);train.add_argument('--output',type=Path,required=True);train.add_argument('--backbone',type=Path,required=True);train.add_argument('--device',default='cpu');train.add_argument('--updates',type=int,default=2000)
    args=p.parse_args(argv);cfg=Config.from_file(args.config) if args.config else Config()
    if args.command=='inspect':print(json.dumps(cfg.document(),indent=2));return
    if args.output.exists():p.error('output must be a new directory')
    torch.set_num_threads(2);torch.manual_seed(0)
    if args.command=='smoke':
        # Smaller test heads do not silently change the proposed real config.
        cfg=replace(cfg,image_size=64,hidden_dim=64,feature_dim=64,batch_size=4)
        learner=Learner(cfg,device=args.device,backbone_path=args.backbone,synthetic=args.synthetic_vision)
        e=synthetic_episode(cfg,n=6);replay=Replay(cfg,reward_version=Reward(cfg).version);replay.add(e,demonstration=True)
        fit_normalization(learner.encoder,[e]);report=[]
        for _ in range(5):report.append(learner.bc_step(replay.sample()))
        for _ in range(4):report.append(learner.update(replay.sample()))
        observation={k:e.observations[k][0] for k in OBS_KEYS};before=learner.act(observation)
        args.output.mkdir(parents=True);learner.save(args.output/'learner.pt')
        other=Learner(cfg,device=args.device,backbone_path=args.backbone,synthetic=args.synthetic_vision);other.load(args.output/'learner.pt')
        np.testing.assert_allclose(other.act(observation),before,atol=1e-7,rtol=1e-6)
        save_episode(args.output/'fixture.npz',e,cfg)
        outcome=dict(role='SYNTHETIC_SOFTWARE_TEST_ONLY',robot_connected=False,robot_commands_sent=False,synthetic_visual_backbone=args.synthetic_vision,
                     update_metrics=report,checkpoint_roundtrip=True,contract=cfg.fingerprint)
        (args.output/'result.json').write_text(json.dumps(outcome,indent=2)+'\n');print(json.dumps(outcome,indent=2));return
    if not cfg.training_ready:p.error('Training is disabled: finish real collection/control/timing qualification before enabling training_ready.')
    files=sorted(set(args.episodes.glob('*.npz'))|set(args.episodes.glob('*/episode.npz'))|set(args.episodes.glob('episodes/*/episode.npz')))
    files=[f for f in files if f.name!='recorded_frames.npz']
    episodes=[load_episode(f,cfg) for f in files]
    episodes=[e for e in episodes if e.metadata.get('success') and e.metadata.get('source')=='human_demo' and bool(e.human.all())]
    if any(not e.metadata.get('live_exposure_delay_qualified') or not e.metadata.get('timing_profile_sha256') for e in episodes):p.error('real camera/action timing must be qualified; audit/re-export the recorded episodes first')
    if len({e.metadata['calibration_version'] for e in episodes})>1:p.error('camera/crop profiles differ; explicitly re-export under one profile before training')
    if len({e.metadata['timing_profile_sha256'] for e in episodes})>1:p.error('timing profiles differ; explicitly re-export with matching alignment before training')
    if len(episodes)<3:p.error('need >=3 real successful episodes; keep whole episodes for validation')
    if args.updates<1:p.error('--updates must be positive')
    # UUID/file ordering is not chronological. Hold out whole later episodes,
    # never neighbouring frames or accidental lexicographic UUID suffixes.
    episodes.sort(key=lambda e:(e.metadata['timestamps_ns'][0],e.metadata.get('episode_id','')))
    hold=max(1,len(episodes)//5);training,validation=episodes[:-hold],episodes[-hold:]
    learner=Learner(cfg,device=args.device,backbone_path=args.backbone);stats=fit_normalization(learner.encoder,training)
    for e in training+validation:cache_visual_features(learner.encoder,e)
    replay=Replay(cfg,reward_version=Reward(cfg).version)
    for e in training:replay.add(e,demonstration=True)
    eval_replay=Replay(cfg,reward_version=Reward(cfg).version,seed=1)
    for e in validation:eval_replay.add(e,demonstration=True)
    args.output.mkdir(parents=True);history=[];best=float('inf')
    for step in range(args.updates):
        row=learner.bc_step(replay.sample());row['update']=step+1
        if (step+1)%50==0 or step+1==args.updates:
            b=eval_replay.sample(min(cfg.batch_size,eval_replay.steps));pred=[]
            for i in range(len(b['action'])):pred.append(learner.act({k:v[i] for k,v in b['obs'].items()}))
            row['validation_action_mse']=float(np.mean((np.array(pred)-b['action'])**2))
            if row['validation_action_mse']<best:
                best=row['validation_action_mse'];learner.save(args.output/'best.pt')
                from .runtime import save_policy
                save_policy(learner,args.output/'best_actor.pt')
            print(json.dumps(row),flush=True)
        history.append(row)
    learner.save(args.output/'last.pt')
    from .runtime import save_policy
    save_policy(learner,args.output/'last_actor.pt')
    (args.output/'training.json').write_text(json.dumps(dict(config=cfg.document(),normalization=stats,train_episodes=[e.metadata.get('episode_id') for e in training],validation_episodes=[e.metadata.get('episode_id') for e in validation],history=history,robot_connected=False),indent=2)+'\n')

if __name__=='__main__':main()
