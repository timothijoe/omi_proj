"""Bounded offline recovery from exact BC and verified terminal rewards.

All encoders stay frozen. Cached features are used only inside update; original
modules are restored before validation/checkpoint export. No ROS or hardware.
"""
from contextlib import contextmanager
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch import nn

from omi_hil_rl.hil.exchange import atomic_json,publish,atomic_torch
from omi_hil_rl.hil.observation_storage import ObservationReader
from .rl_networks import StereoSAC
from .rl_prepare import load_session


class FixedFeatures(nn.Module):
    def forward(self,obs):return obs['_fixed_features']


@contextmanager
def cached_frozen_encoders(agent):
    if agent.trainable_encoder_modules() or any(p.requires_grad for p in agent.actor.encoder.parameters()):
        raise ValueError('feature cache requires a completely frozen encoder')
    modules=[agent.actor,agent.critic,agent.target,agent.bc_reference]
    originals=[m.encoder for m in modules]
    shared=FixedFeatures()
    try:
        agent.actor.encoder=agent.critic.encoder=shared
        agent.target.encoder=FixedFeatures();agent.bc_reference.encoder=FixedFeatures()
        yield
    finally:
        for model,encoder in zip(modules,originals):model.encoder=encoder


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stack_obs(observations,device):
    return {k:torch.as_tensor(np.stack([o[k] for o in observations]),device=device) for k in observations[0]}


@torch.inference_mode()
def predict_features(head,features,device):
    result=[]
    for start in range(0,len(features),256):
        result.append(head(torch.as_tensor(features[start:start+256],device=device))[:,:6].tanh().cpu().numpy())
    return np.concatenate(result)


def policy_metrics(prediction,baseline,target=None):
    old=np.linalg.norm(baseline[:,:3],axis=1);new=np.linalg.norm(prediction[:,:3],axis=1)
    approach=old>.15
    ratio=float(np.median(new[approach]/old[approach])) if approach.any() else 1.
    cosine=np.sum(prediction[:,:3]*baseline[:,:3],axis=1)/np.maximum(new*old,1e-9)
    result=dict(bc_drift_mse=float(np.mean((prediction-baseline)**2)),
        bc_drift_max_abs=float(np.max(abs(prediction-baseline))),approach_speed_ratio=ratio,
        approach_cosine_mean=float(cosine[approach].mean()) if approach.any() else 1.)
    if target is not None:result['human_mse']=float(np.mean((prediction-target)**2))
    return result


def train(settings):
    source=Path(settings['source_run']).resolve();data_root=Path(settings['repaired_data']).resolve()
    output=Path(settings['run']).resolve()
    if output.exists():raise ValueError('recovery training requires a new directory')
    recovery=json.loads((data_root/'replay_verification.json').read_text())
    if recovery['positive_rewards']!=14:raise ValueError('verified recovery reward count changed')
    _,config=load_session(source);recipe=json.loads((source/'recipe.json').read_text())
    bc_path=source/'checkpoints/update_000000000/actor.pt'
    initial=torch.load(bc_path,map_location='cpu',weights_only=True)
    torch.set_num_threads(2);torch.manual_seed(settings['seed']);np.random.seed(settings['seed'])
    rng=np.random.default_rng(settings['seed']);device=settings['device']
    agent=StereoSAC(recipe,config.replay_contract(),device=device,freeze_encoder=True,
        train_tactile_encoder=False,train_fusion_layer=False,train_geometry_encoder=False,
        critic_warmup_updates=settings['critic_warmup_updates'],bc_weight=settings['bc_weight'],
        bc_anchor_weight=settings['bc_anchor_weight'],actor_learning_rate=settings['actor_learning_rate'],
        learning_rate=settings['critic_learning_rate'],encoder_learning_rate=1e-5,
        gamma=.98,tau=.005,critic_actor_ratio=2,image_augmentation=False)
    agent.initialize_bc(initial,provenance=dict(path=str(bc_path),sha256=sha(bc_path),recovery=True))
    frozen={k:v.detach().cpu().clone() for k,v in agent.actor.encoder.state_dict().items()}
    output.mkdir(parents=True);shutil.copytree(source/'perception',output/'perception')
    for n in ('config.json','recipe.json'):shutil.copy2(source/n,output/n)
    session=json.loads((source/'async_session.json').read_text())
    session.update(training_data_policy='recovered_session_only',stereo_recordings=[],
        recovered_source=str(data_root),max_total_episodes=300)
    atomic_json(output/'async_session.json',session)
    atomic_json(output/'dataset.json',dict(episodes=[],training_data_policy='recovered_session_only',source=str(data_root)))
    atomic_json(output/'recovery_settings.json',settings)
    atomic_json(output/'training_hold.json',dict(reason='offline recovery candidate: fixed evaluation only until operator verifies it',inference_only_allowed=True))
    atomic_json(output/'recovery_status.json',dict(phase='ENCODING',updates=0))
    replay_dir=data_root/'verification_replay'
    with sqlite3.connect('file:'+str((replay_dir/'catalog.sqlite3').resolve())+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        rows=[dict(x) for x in db.execute('SELECT * FROM records ORDER BY stamp,id')]
    for row in rows:row['meta']=json.loads(row['metadata'])
    assert sum(r['meta']['reward']>0 for r in rows)==14
    episodes={r['meta']['episode'] for r in rows}
    successes=sorted({r['meta']['episode'] for r in rows if r['meta']['reward']>0 and
        any(x['human'] and x['meta']['episode']==r['meta']['episode'] for x in rows)})
    failures=sorted(episodes-{r['meta']['episode'] for r in rows if r['meta']['reward']>0})
    heldout=set(rng.choice(successes,2,replace=False))|set(rng.choice(failures,2,replace=False))
    atomic_json(output/'split.json',dict(training_episodes=sorted(episodes-heldout),heldout_episodes=sorted(heldout),
        original_bc_validation='used only for fidelity guard; previously used for BC selection'))
    reader=ObservationReader(cache_size=96);feature_ids={};features=[];pending=[]
    def flush():
        if not pending:return
        obs=[reader.read(p)[1] for _,p in pending]
        with torch.inference_mode():values=agent.actor.encoder(stack_obs(obs,device)).cpu().numpy()
        for (i,_),v in zip(pending,values):features[i]=v.copy()
        pending.clear()
    def encode_path(path):
        with np.load(path,allow_pickle=False) as z:meta=json.loads(str(z['metadata']))
        key=tuple(meta['observation_storage']['observation']['frames'])
        if key not in feature_ids:
            i=len(features);feature_ids[key]=i;features.append(None);pending.append((i,path))
            if len(pending)>=settings.get('encoding_batch_size',1):flush()
        return feature_ids[key]
    reuse=Path(settings['reuse_feature_cache_from']) if settings.get('reuse_feature_cache_from') else None
    if reuse is not None:
        identity=json.loads((reuse/'cache_identity.json').read_text())
        if (identity['initial_bc_sha256']!=sha(bc_path) or
                identity['repaired_report_sha256']!=sha(data_root/'recovery_report.json') or identity['all_rows']!=len(rows)):
            raise ValueError('feature cache identity mismatch')
        with np.load(reuse/'feature_cache.npz') as cache:
            features=cache['features'].copy();ci=cache['current_i'];ni=cache['next_i']
            for i,row in enumerate(rows):row['current_i']=int(ci[i]);row['next_i']=int(ni[i])
        print('REUSED_FROZEN_FEATURE_CACHE:',reuse,flush=True)
    else:
        for i,row in enumerate(rows):
            row['current_i']=encode_path((replay_dir/row['path']).resolve())
            row['next_i']=encode_path((replay_dir/row['next_path']).resolve())
            if i%500==0:
                atomic_json(output/'recovery_status.json',dict(phase='ENCODING',rows=i,total_rows=len(rows),unique_observations=len(features)))
                print('ENCODING',i,'/',len(rows),flush=True)
        flush();features=np.stack(features).astype(np.float32)
    current=features[[r['current_i'] for r in rows]];nxt=features[[r['next_i'] for r in rows]]
    actions=np.asarray([r['meta']['executed_action'] for r in rows],np.float32)
    rewards=np.asarray([[r['meta']['reward']] for r in rows],np.float32)
    dones=np.asarray([[r['meta']['terminated']] for r in rows],np.float32)
    is_train=np.asarray([r['meta']['episode'] not in heldout for r in rows])
    human=np.asarray([bool(r['human']) for r in rows])
    train_ids=np.flatnonzero(is_train);human_ids=np.flatnonzero(is_train&human)
    positives=np.flatnonzero(is_train&(rewards[:,0]>0));val_ids=np.flatnonzero(~is_train&human)
    if len(positives)<1 or len(human_ids)<1 or len(val_ids)<1:raise ValueError('invalid train/validation split')
    np.savez_compressed(output/'feature_cache.npz',features=features,current_i=[r['current_i'] for r in rows],
        next_i=[r['next_i'] for r in rows],actions=actions,rewards=rewards,dones=dones,is_train=is_train,human=human)
    # Original BC validation: geometry was never part of this recovery training.
    cache_root=Path(settings['bc_dataset']);manifest=json.loads((cache_root/'dataset.json').read_text())
    val_features=[];val_labels=[];geo_cache={}
    for record in manifest['records']:
        if record['split']!='validation':continue
        if sha(record['source_file'])!=record['source_sha256']:raise ValueError('BC validation source changed')
        _,obs=reader.read(record['source_file']);geometry=[]
        for name in record['frames']:
            if name not in geo_cache:
                if sha(cache_root/name)!=manifest['frame_sha256'][name]:raise ValueError('validation geometry changed')
                with np.load(cache_root/name) as f:geo_cache[name]=f['stereo_geometry'].copy()
            geometry.append(geo_cache[name])
        obs['stereo_geometry']=np.stack(geometry)
        with torch.inference_mode():val_features.append(agent.actor.encoder(stack_obs([obs],device))[0].cpu().numpy())
        val_labels.append(record['action'])
    bc_features=np.stack(val_features);bc_labels=np.asarray(val_labels,np.float32)
    baseline_head=deepcopy(agent.actor.head).requires_grad_(False).eval()
    bc_baseline=predict_features(baseline_head,bc_features,device)
    hold_baseline=predict_features(baseline_head,current[val_ids],device)
    baseline_bc_mse=float(np.mean((bc_baseline-bc_labels)**2))
    baseline_human_mse=float(np.mean((hold_baseline-actions[val_ids])**2))
    atomic_json(output/'cache_identity.json',dict(initial_bc_sha256=sha(bc_path),repaired_report_sha256=sha(data_root/'recovery_report.json'),
        all_rows=len(rows),training_rows=len(train_ids),training_human=len(human_ids),training_positive_terminals=len(positives),
        heldout_rows=int((~is_train).sum()),heldout_human=len(val_ids),bc_validation_samples=len(bc_labels)))
    def batch(ids):
        return NS(observations={'_fixed_features':torch.from_numpy(current[ids])},
            next_observations={'_fixed_features':torch.from_numpy(nxt[ids])},actions=torch.from_numpy(actions[ids]),
            rewards=torch.from_numpy(rewards[ids]),dones=torch.from_numpy(dones[ids]))
    checkpoints=[];positive_hits=0;actor_updates=0;selected=None
    for step in range(1,settings['updates']+1):
        ids=np.concatenate((rng.choice(positives,4),rng.choice(human_ids,6),rng.choice(train_ids,6)));rng.shuffle(ids)
        human_batch=batch(rng.choice(human_ids,16))
        with cached_frozen_encoders(agent):metrics=agent.update(batch(ids),human_batch)
        positive_hits+=metrics['positive_reward_count'];actor_updates+=int('actor_loss' in metrics)
        if metrics['positive_reward_count']<4 or abs(metrics['terminal_target_mean']-1.)>1e-6:
            raise RuntimeError('positive terminal reward not used by Critic')
        if step%50==0:
            atomic_json(output/'recovery_status.json',dict(phase='TRAINING',updates=step,actor_updates=actor_updates,
                positive_reward_hits=positive_hits,metrics=metrics))
            print('RECOVERY_UPDATE',step,'actor',actor_updates,'positive_hits',positive_hits,flush=True)
        if step>=settings['critic_warmup_updates'] and step%200==0:
            bc_pred=predict_features(agent.actor.head,bc_features,device)
            hold_pred=predict_features(agent.actor.head,current[val_ids],device)
            bc_stats=policy_metrics(bc_pred,bc_baseline,bc_labels)
            held=policy_metrics(hold_pred,hold_baseline,actions[val_ids])
            guard=settings.get('fidelity_guard',{})
            passed=(bc_stats['human_mse']<=baseline_bc_mse*guard.get('max_mse_ratio',1.1) and
                held['human_mse']<=baseline_human_mse*guard.get('max_mse_ratio',1.1) and
                guard.get('min_speed_ratio',.8)<=bc_stats['approach_speed_ratio']<=guard.get('max_speed_ratio',1.2) and
                bc_stats['approach_cosine_mean']>=guard.get('min_cosine',.95) and bc_stats['bc_drift_mse']<=guard.get('max_drift_mse',.0025))
            row=dict(updates=step,actor_updates=actor_updates,bc_validation=bc_stats,recovery_holdout=held,fidelity_guard_passed=passed)
            checkpoints.append(row);atomic_json(output/'validation_history.json',checkpoints)
            folder=output/'candidates'/f'update_{step:09d}';folder.mkdir(parents=True);publish(folder,agent)
            if passed:selected=folder;selected_metrics=row
            print('CANDIDATE',json.dumps(row),flush=True)
    if selected is None:raise RuntimeError('no recovery candidate passed fidelity guards; do not publish a degraded model')
    for k,v in agent.actor.encoder.state_dict().items():
        if not torch.equal(v.cpu(),frozen[k]):raise RuntimeError('frozen encoder changed')
    (output/'last').mkdir();publish(output/'last',agent)
    for n in ('actor.pt','learner.pt'):shutil.copy2(selected/n,output/n)
    # Verify cached-feature training did not leak its adapter into exported architecture.
    restored=StereoSAC.restore(torch.load(output/'learner.pt',map_location='cpu',weights_only=True),device=device,
        expected_contract=config.replay_contract())
    deployment_errors=[]
    for ident in val_ids[np.linspace(0,len(val_ids)-1,min(16,len(val_ids))).round().astype(int)]:
        path=Path(rows[ident]['path']);_,raw=reader.read(path if path.is_absolute() else replay_dir/path)
        with torch.inference_mode():actual=restored.actor.sample(stack_obs([raw],device),True)[0].cpu().numpy()
        expected=predict_features(restored.actor.head,current[ident:ident+1],device)
        deployment_errors.append(float(abs(actual-expected).max()))
        # Encode the cache with deployment's batch size 1. Do not accept a
        # batch-shape numerical mismatch as if it were deployment equivalence.
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
    result=dict(status='fixed_evaluation_candidate_ready',selected=selected_metrics,updates_executed=settings['updates'],
        actor_updates_executed=actor_updates,positive_reward_hits=positive_hits,all_encoder_weights_unchanged=True,
        baseline_bc_validation_mse=baseline_bc_mse,baseline_recovery_holdout_mse=baseline_human_mse,
        raw_deployment_cache_max_abs_error=max(deployment_errors),raw_deployment_checks=len(deployment_errors),
        source_run_modified=False,robot_publishers_created=0,physical_insertion_success_not_yet_measured=True,
        changes=['repaired real terminal rewards','25 percent positive-terminal Critic sampling including warmup',
                 'all feature encoders frozen','BC imitation plus original-BC distillation','actor learning rate 1e-6'])
    atomic_json(output/'recovery_report.json',result);atomic_json(output/'recovery_status.json',dict(phase='READY',**result))
    print('RECOVERY_READY',output,json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--settings',type=Path,required=True);a=p.parse_args()
    train(json.loads(a.settings.read_text()))
