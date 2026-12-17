"""Build and evaluate offline actor-repair pairs. Never starts ROS or a robot.

Uses a versioned episode manifest and preserves its BC validation split. Online
history is training/replay data, not an unseen test. Additional completed manual
episodes can be supplied for a separate, non-selection evaluation.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .actor_repair import ActorRepair, state_digest, stereo_shift
from .config import Config
from .data import load_episode
from .learning import Learner
from .runtime import Policy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def validate_episode(path, cfg, *, expected_sha=None):
    path = Path(path).resolve()
    digest = sha(path)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError('source episode hash changed: '+str(path))
    summary = json.loads(path.with_name('summary.json').read_text())
    e = load_episode(path, cfg)
    if not summary.get('rl_episode_exported') or summary['id'] != e.metadata['episode_id']:
        raise ValueError('completed, exported episode required')
    if e.metadata['source'] not in ('human_demo', 'online_rl'):
        raise ValueError('only real task episodes allowed')
    if not e.metadata.get('live_exposure_delay_qualified'):
        raise ValueError('qualified exposure timing required')
    if sha(path) != digest:
        raise ValueError('episode changed while reading')
    return e, dict(path=str(path), sha256=digest, id=e.metadata['episode_id'])


@torch.inference_mode()
def encode_bank(encoder, episodes, groups, *, augment=False, chunk=64):
    device = next(encoder.parameters()).device
    encoder.eval()
    rng = np.random.default_rng(991)
    banks = []
    for bank in range(3 if augment else 1):
        rows = []
        for e, group in zip(episodes, groups):
            for start in range(0, len(e.actions), chunk):
                end = min(start+chunk, len(e.actions))
                obs = {k:torch.as_tensor(v[start:end], device=device) for k,v in e.observations.items() if k != 'visual_maps'}
                if bank and group in ('demo_train', 'online_replay'):
                    offsets = rng.integers(0, 9, (end-start, 2, 2))
                    obs['rgb'] = stereo_shift(obs['rgb'], offsets)
                rows.append(encoder(obs).cpu())
        banks.append(torch.cat(rows))
    return torch.stack(banks).to(device)


@torch.inference_mode()
def evaluate(actor, features, episodes, groups, cfg):
    rows = [];offset = 0
    actor.eval()
    for e, group in zip(episodes, groups):
        n = len(e.actions);predictions = [];std = []
        for start in range(offset, offset+n, 128):
            d = actor.distribution(features[start:min(start+128,offset+n)])
            predictions.append(torch.tanh(d.loc).cpu().numpy());std.append(d.scale.cpu().numpy())
        predicted = np.concatenate(predictions);std = np.concatenate(std)
        human = e.human;moving = human & (np.linalg.norm(e.actions,axis=1)>.02)
        previous = e.observations['state'][:-1,-1,47:53]/np.array([cfg.action_translation_m]*3+[cfg.action_rotation_rad]*3)
        changing = human & (np.linalg.norm(e.actions-previous,axis=1)>.08)
        error = (predicted-e.actions)**2
        rows.append(dict(id=e.metadata['episode_id'],group=group,outcome=e.metadata['outcome'],
                         samples=n,human_samples=int(human.sum()),
                         human_mse=float(error[human].mean()) if human.any() else None,
                         moving_mse=float(error[moving].mean()) if moving.any() else None,
                         changing_mse=float(error[changing].mean()) if changing.any() else None,
                         saturation_fraction=float((abs(predicted)>.9).mean()),
                         max_pre_tanh_std=float(std.max())))
        offset += n
    aggregate = {}
    for group in sorted(set(groups)):
        subset = [r for r in rows if r['group']==group]
        aggregate[group] = {key:float(np.mean([r[key] for r in subset if r[key] is not None]))
                            for key in ('human_mse','moving_mse','changing_mse','saturation_fraction','max_pre_tanh_std')}
    return dict(episodes=rows,aggregate=aggregate)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--initial-learner',type=Path,required=True)
    p.add_argument('--initial-policy',type=Path,required=True)
    p.add_argument('--backbone',type=Path,required=True)
    p.add_argument('--data-manifest',type=Path,required=True)
    p.add_argument('--later-evaluation',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--learning-rate',type=float,default=3e-5)
    p.add_argument('--augmentation',choices=('none','stereo-shift','compare'),default='compare')
    args=p.parse_args(argv)
    if args.output.exists():p.error('output must be new')
    if not 1<=args.steps<=10000 or not args.seeds or len(set(args.seeds))!=len(args.seeds):p.error('invalid steps/seeds')
    if not np.isfinite(args.learning_rate) or args.learning_rate<=0:p.error('invalid learning rate')
    cfg=Config.from_file(args.config);torch.set_num_threads(2)
    if cfg.batch_size<2:p.error('two replay pools require batch_size>=2')
    original_hashes={str(f.resolve()):sha(f) for f in (args.initial_learner,args.initial_policy,args.data_manifest,args.backbone)}
    manifest=json.loads(args.data_manifest.read_text());episodes=[];groups=[];sources=[];ids=set()
    profile=timing=reward=None
    def add(path, group, expected=None):
        nonlocal profile,timing,reward
        e,source=validate_episode(path,cfg,expected_sha=expected)
        if e.metadata['episode_id'] in ids:raise ValueError('duplicate physical episode')
        ids.add(e.metadata['episode_id'])
        current=(e.metadata['calibration_version'],e.metadata.get('timing_profile_sha256'),e.metadata['reward_version'])
        if profile is None:profile,timing,reward=current
        if current!=(profile,timing,reward):raise ValueError('mixed camera/timing/reward contracts')
        if group.startswith('demo') and (e.metadata['source']!='human_demo' or not e.metadata['success'] or not e.human.all()):raise ValueError('formal demonstrations must be successful and human')
        if group=='online_replay' and e.metadata['source']!='online_rl':raise ValueError('online replay provenance mismatch')
        if group!='later_evaluation' and not json.loads(Path(source['path']).parents[2].joinpath('status.json').read_text()).get('closed'):raise ValueError('training sources must be closed')
        source['group']=group;episodes.append(e);groups.append(group);sources.append(source)
    for row in manifest:
        if row['source']=='human_demo':
            group={'bc_train':'demo_train','bc_validation':'demo_validation'}[row['split']]
        else:group='online_replay'
        add(row['path'],group,row['sha256'])
    for path in args.later_evaluation:add(path,'later_evaluation')
    if groups.count('demo_train')<3 or not groups.count('demo_validation') or not groups.count('online_replay'):p.error('separate demo training/validation and online history required')
    initial=Learner(cfg,device=args.device,backbone_path=args.backbone);initial.load(args.initial_learner)
    if initial.synthetic:p.error('real candidate needs a real source')
    source_policy=Policy.load(args.initial_policy,device='cpu')
    if source_policy.cfg!=cfg or source_policy.encoder.backbone_hash!=initial.encoder.backbone_hash:
        p.error('source policy configuration/backbone mismatch')
    for name in ('encoder','actor'):
        if state_digest(getattr(initial,name).state_dict())!=state_digest(getattr(source_policy,name).state_dict()):p.error('source learner/actor pair mismatch')
    if (initial.updates!=source_policy.version or initial.actor_updates!=source_policy.actor_updates
            or initial.offline_actor_updates!=source_policy.offline_actor_updates):p.error('source counter mismatch')
    del source_policy
    args.output.mkdir(parents=True)
    variants=['none','stereo-shift'] if args.augmentation=='compare' else [args.augmentation]
    protocol=dict(schema='omi-offline-actor-repair-protocol-v1',created_ns=time.time_ns(),sources=sources,
                  initial_hashes=original_hashes,source_sac_updates=initial.updates,source_actor_updates=initial.actor_updates,
                  steps=args.steps,seeds=args.seeds,learning_rate=args.learning_rate,variants=variants,
                  batch_demo_fraction=.5,selection='Fixed first seed exports. Prefer stereo only if mean demo-validation and replay-moving MSE both improve over plain. Later evaluation never selects the variant.',
                  limitation='Online history was seen by source model; BC validation previously used for checkpoint selection. Later evaluation is separate.',
                  hardware_access=False,source_files_modified=False)
    write(args.output/'protocol.json',protocol)
    bank=encode_bank(initial.encoder,episodes,groups,augment='stereo-shift' in variants)
    baseline=evaluate(initial.actor,bank[0],episodes,groups,cfg);write(args.output/'baseline.json',baseline)
    offset=0;demo=[];online=[]
    for e,group in zip(episodes,groups):
        pool=np.arange(offset,offset+len(e.actions))[e.human]
        if group=='demo_train':demo.extend(pool)
        if group=='online_replay':online.extend(pool)
        offset+=len(e.actions)
    if not demo or not online:p.error('human actions required in both sampling pools')
    actions=torch.as_tensor(np.concatenate([e.actions for e in episodes]),device=args.device)
    results=[]
    for variant in variants:
        for seed in args.seeds:
            learner=Learner(cfg,device=args.device,backbone_path=args.backbone);learner.load(args.initial_learner)
            repair=ActorRepair(learner,learning_rate=args.learning_rate,provenance=dict(
                source_learner_sha256=original_hashes[str(args.initial_learner.resolve())],source_actor_sha256=original_hashes[str(args.initial_policy.resolve())],
                data_manifest_sha256=original_hashes[str(args.data_manifest.resolve())],variant=variant,seed=seed,
                training_episode_ids=[s['id'] for s in sources if s['group'] in ('demo_train','online_replay')]))
            rng=np.random.default_rng(seed);aug_rng=np.random.default_rng(seed+991);history=[]
            for step in range(1,args.steps+1):
                n=cfg.batch_size;sample=np.r_[rng.choice(demo,n//2),rng.choice(online,n-n//2)];rng.shuffle(sample)
                indices=torch.as_tensor(sample,device=args.device)
                choice=torch.as_tensor(aug_rng.integers(0,3,n) if variant=='stereo-shift' else np.zeros(n,dtype=np.int64),device=args.device)
                features=bank[choice,indices]
                metrics=repair.step_encoded(features,actions[indices],torch.ones(n,dtype=torch.bool,device=args.device),encoder_digest=repair.encoder_digest)
                if step==args.steps or step%200==0:
                    evaluation=evaluate(learner.actor,bank[0],episodes,groups,cfg);history.append(dict(step=step,metrics=metrics,evaluation=evaluation))
                    print(variant,seed,step,json.dumps(evaluation['aggregate']),flush=True)
            repair.verify_and_finalize()
            pair=None
            if seed==args.seeds[0]:
                pair=repair.export_pair(args.output/variant)
                # Strict restoration proves that this is a continuable paired
                # learner, rather than the old unpaired research state bundle.
                restored=Learner(cfg,device='cpu',backbone_path=args.backbone);restored.load(args.output/variant/'learner.pt')
                assert restored.offline_actor_updates==learner.offline_actor_updates
                for name in ('encoder','actor'):assert state_digest(getattr(restored,name).state_dict())==state_digest(getattr(learner,name).state_dict())
                try:Policy.load(args.output/variant/'actor.pt',for_execution=True)
                except ValueError as exc:
                    if 'offline actor repair' not in str(exc):raise
                else:raise RuntimeError('candidate execution must be blocked')
                del restored
            results.append(dict(variant=variant,seed=seed,history=history,pair=pair));write(args.output/'results.json',results)
            del learner,repair
    def score(variant,group,key):
        return float(np.mean([r['history'][-1]['evaluation']['aggregate'][group][key] for r in results if r['variant']==variant]))
    selected='none' if 'none' in variants else variants[0]
    if len(variants)==2 and all(score('stereo-shift',g,k)<score('none',g,k) for g,k in [('demo_validation','human_mse'),('online_replay','moving_mse')]):selected='stereo-shift'
    validation_passed=all(score(selected,g,k)<baseline['aggregate'][g][k] for g,k in [('demo_validation','human_mse'),('online_replay','human_mse'),('online_replay','moving_mse'),('online_replay','changing_mse')])
    saturation_ok=all(r['history'][-1]['evaluation']['aggregate'][g]['saturation_fraction']<=baseline['aggregate'][g]['saturation_fraction']+.001 for r in results if r['variant']==selected for g in ('demo_validation','online_replay'))
    for path,digest in original_hashes.items():
        if sha(path)!=digest:raise RuntimeError('initial input changed during repair')
    for source in sources:
        if sha(source['path'])!=source['sha256']:raise RuntimeError('episode changed during repair')
    recommendation=dict(selected_variant=selected,selection_used_later_evaluation=False,
                        offline_validation_passed=validation_passed and saturation_ok,
                        candidate_directory=str(args.output/selected),rollback=dict(learner=str(args.initial_learner),actor=str(args.initial_policy),hashes=original_hashes),
                        execution_qualified=False,production_model_changed=False,source_hashes_unchanged=True,
                        next='Review complete offline results; field qualification and explicit user motion permission still required. No automatic deployment or rollback.')
    write(args.output/'recommendation.json',recommendation)
    print(json.dumps(recommendation,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
