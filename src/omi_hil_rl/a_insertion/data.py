"""Versioned episode files and train-only normalization; no raw evidence rewriting."""
import json
from pathlib import Path
import numpy as np
from .config import STATE_FIELDS
from .replay import Episode,OBS_KEYS


def save_episode(path,episode,cfg):
    episode.validate(cfg);path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    arrays={**{'observation_'+k:v for k,v in episode.observations.items()},**{k:getattr(episode,k) for k in ['actions','rewards','terminated','truncated','human']}}
    with path.open('xb') as stream:np.savez_compressed(stream,**arrays,metadata=json.dumps(episode.metadata))


def load_episode(path,cfg):
    with np.load(path,allow_pickle=False) as f:
        e=Episode(observations={k:f['observation_'+k].copy() for k in OBS_KEYS},
                  **{k:f[k].copy() for k in ['actions','rewards','terminated','truncated','human']},metadata=json.loads(str(f['metadata'])))
        if 'observation_visual_maps' in f:e.observations['visual_maps']=f['observation_visual_maps'].copy()
    exclusion=Path(path).with_name('evaluation_exclusion.json')
    if exclusion.exists():
        record=json.loads(exclusion.read_text())
        if record.get('exclude_from_training') is not True:raise ValueError('invalid evaluation exclusion record')
        e.metadata['training_excluded']=True
        e.metadata['training_exclusion_evidence']=str(exclusion)
    e.validate(cfg);return e


def cache_visual_features(encoder,episode,*,chunk=32):
    """Exact frozen float32 features, keyed by backbone and pixel contract; raw RGB retained.
    No pixel augmentation may be applied after caching. Invalidate on backbone/crop change.
    """
    import torch
    if encoder.synthetic:raise ValueError('real immutable backbone required for reusable visual cache')
    device=next(encoder.parameters()).device;outputs=[]
    encoder.backbone.eval()
    for i in range(0,len(episode.actions)+1,chunk):
        rgb=torch.as_tensor(episode.observations['rgb'][i:i+chunk],device=device)
        outputs.append(encoder.frozen_visual(rgb).cpu().numpy().copy())
    episode.observations['visual_maps']=np.concatenate(outputs).astype(np.float32)
    episode.metadata['visual_cache_backbone_sha256']=encoder.backbone_hash
    episode.metadata['visual_cache_contract']=encoder.cfg.fingerprint


def cache_reference_actions(learner,episode,*,chunk=64):
    """In-memory fixed-reference outputs, keyed by the complete reference pair.

    Only valid for the unaugmented observations that produced them. Refresh
    when reference weights change; never writes to the original episode file.
    """
    if not learner.cfg.policy_reference_coefficient:return
    if learner.reference_encoder is None or learner.reference_actor is None or not learner.policy_reference_fingerprint:
        raise ValueError('policy reference is not initialized')
    if 'visual_maps' in episode.observations and episode.metadata.get('visual_cache_backbone_sha256')!=learner.reference_encoder.backbone_hash:
        raise ValueError('visual cache differs from policy reference backbone')
    import torch
    outputs=[]
    with torch.inference_mode():
        for i in range(0,len(episode.actions)+1,chunk):
            obs={k:torch.as_tensor(v[i:i+chunk],device=learner.device) for k,v in episode.observations.items() if k!='reference_action'}
            action,_=learner.reference_actor(learner.reference_encoder(obs),deterministic=True)
            outputs.append(action.cpu().numpy().copy())
    episode.observations['reference_action']=np.concatenate(outputs).astype(np.float32)
    episode.metadata['policy_reference_cache_sha256']=learner.policy_reference_fingerprint


def fit_normalization(encoder,training_episodes):
    """Only supplied TRAIN episodes; no running updates during evaluation/deployment."""
    import torch
    if not training_episodes:raise ValueError('normalization requires training episodes')
    state=np.concatenate([e.observations['state'][:,-1] for e in training_episodes]).astype(np.float64)
    mask=np.concatenate([e.observations['state_mask'][:,-1] for e in training_episodes]);count=mask.sum(0)
    clean=np.where(mask,state,0);mean=clean.sum(0)/np.maximum(count,1)
    std=np.sqrt(np.where(mask,(state-mean)**2,0).sum(0)/np.maximum(count,1))
    floor_values={'wrench_a':[1,1,1,.1,.1,.1],'twist_a':[.01]*3+[.1]*3,'tracking_error_a':[.001]*3+[.01]*3,
                  'start_error_a':[.005]*3+[.05]*3,'socket_error_a':[.005]*3+[.05]*3,'q':[.1]*7,'qd':[.1]*7,
                  'gravity_a':[1]*3,'previous_action_a':[.0005]*3+[.005]*3,'gripper_aperture':[.001],
                  'gripper_effort':[1],'contact_score':[.1],'force_trusted':[1]}
    floors=np.concatenate([floor_values[n] for n,_,_ in STATE_FIELDS]);std=np.maximum(std,floors)
    touch=np.concatenate([e.observations['tactile'] for e in training_episodes]).astype(np.float64)
    tm=np.concatenate([e.observations['tactile_mask'] for e in training_episodes])[:,:,:,None,None]
    tm=np.broadcast_to(tm,touch.shape);tc=tm.sum((0,3,4));tmean=np.where(tm,touch,0).sum((0,3,4))/np.maximum(tc,1)
    tstd=np.sqrt(np.where(tm,(touch-tmean[None,:,:,None,None])**2,0).sum((0,3,4))/np.maximum(tc,1));tstd=np.maximum(tstd,1e-3)
    with torch.no_grad():
        for name,value in [('state_mean',mean),('state_std',std),('touch_mean',tmean),('touch_std',tstd)]:
            getattr(encoder,name).copy_(torch.as_tensor(value,dtype=torch.float32,device=getattr(encoder,name).device))
    return {'state_count':count.tolist(),'tactile_count':tc.tolist(),'fit_episode_ids':[e.metadata.get('episode_id') for e in training_episodes]}
