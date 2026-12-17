"""Episode-owned frame arrays: no repeated image history and no reset crossing."""
from dataclasses import dataclass
import numpy as np
from .contracts import validate_observation

OBS_KEYS=('rgb','state','state_mask','tactile','tactile_mask')

@dataclass
class Episode:
    observations:dict
    actions:np.ndarray       # actual accepted normalized actions, not discarded policy proposals
    rewards:np.ndarray
    terminated:np.ndarray
    truncated:np.ndarray
    human:np.ndarray
    metadata:dict

    def validate(self,cfg):
        n=len(self.actions)
        if n<1 or self.actions.shape!=(n,6) or not np.isfinite(self.actions).all() or np.max(abs(self.actions))>1+1e-6:raise ValueError('invalid accepted actions')
        for k in OBS_KEYS:
            if len(self.observations[k])!=n+1:raise ValueError('episode needs N+1 real observations: '+k)
        for i in [0,n]:validate_observation({k:v[i] for k,v in self.observations.items()},cfg)
        for a in [self.rewards,self.terminated,self.truncated,self.human]:
            if a.shape!=(n,):raise ValueError('invalid transition labels')
        if not np.isfinite(self.rewards).all():raise ValueError('invalid rewards')
        for a in [self.terminated,self.truncated,self.human]:
            if a.dtype!=np.bool_:raise ValueError('boolean labels required')
        ends=self.terminated|self.truncated
        if ends[:-1].any() or not ends[-1]:raise ValueError('exactly one final boundary required')
        if self.metadata.get('contract')!=cfg.fingerprint:raise ValueError('observation/action contract mismatch')
        for key in ['reward_version','grasp_version','calibration_version','source']:
            if key not in self.metadata:raise ValueError('missing provenance '+key)
        if not str(self.metadata['source']).startswith('SYNTHETIC'):
            if len(self.metadata.get('command_ids',[]))!=n or not all(self.metadata.get('command_ids',[])):
                raise ValueError('real transitions require accepted-command provenance')
            accepted=self.metadata.get('command_accepted',[])
            if len(accepted)!=n or not all(x is True for x in accepted):raise ValueError('rejected/unknown command cannot enter replay')
            if self.metadata.get('post_stop_terminal_capture') is not True:raise ValueError('real episode requires verified post-stop terminal observation')
        if 'timestamps_ns' not in self.metadata:raise ValueError('actual transition timestamps required')
        t=np.array(self.metadata['timestamps_ns'],np.int64)
        if t.shape!=(n+1,) or np.any(np.diff(t)<=0):raise ValueError('noncausal timestamps')
        if np.max(np.diff(t))>250_000_000:raise ValueError('feedback gap: cut segment instead of fabricating a transition')
        for key in ['state','tactile']:
            mask=self.observations[key+'_mask']
            if key=='tactile':mask=np.broadcast_to(mask[:,:,:,None,None],self.observations[key].shape)
            if not np.isfinite(self.observations[key][mask]).all():raise ValueError('nonfinite valid episode '+key)
        if 'visual_maps' in self.observations:
            maps=self.observations['visual_maps'];side=(cfg.image_size+31)//32
            if maps.shape!=(n+1,3,512,side,side) or maps.dtype!=np.float32 or not np.isfinite(maps).all():raise ValueError('invalid frozen visual cache')
            if not self.metadata.get('visual_cache_backbone_sha256') or self.metadata.get('visual_cache_contract')!=cfg.fingerprint:raise ValueError('unversioned visual cache')
        if 'reference_action' in self.observations:
            values=self.observations['reference_action']
            if values.shape!=(n+1,6) or values.dtype!=np.float32 or not np.isfinite(values).all() or np.max(abs(values))>1+1e-6:
                raise ValueError('invalid reference action cache')
            if not self.metadata.get('policy_reference_cache_sha256'):raise ValueError('unversioned reference action cache')

class Replay:
    def __init__(self,cfg,*,reward_version,seed=0):
        self.cfg=cfg;self.reward_version=reward_version;self.episodes=[];self.steps=0;self.rng=np.random.default_rng(seed)
    def add(self,episode,*,demonstration=False):
        if episode.metadata.get('training_excluded'):raise ValueError('evaluation-only episode cannot enter training replay')
        if episode.metadata.get('source')=='hardware_commissioning':raise ValueError('hardware commissioning data cannot enter training replay')
        episode.validate(self.cfg)
        if episode.metadata['reward_version']!=self.reward_version:raise ValueError('mixed reward versions: relabel explicitly first')
        if self.episodes:
            first=self.episodes[0][0].metadata
            if episode.metadata['calibration_version']!=first['calibration_version']:raise ValueError('mixed camera/crop profiles: explicitly re-export under one profile first')
            if episode.metadata.get('timing_profile_sha256')!=first.get('timing_profile_sha256'):raise ValueError('mixed timing profiles: explicitly re-export with matching alignment first')
        if len(episode.actions)>self.cfg.max_replay_transitions:raise ValueError('episode exceeds capacity')
        self.episodes.append((episode,bool(demonstration)));self.steps+=len(episode.actions)
        while self.steps>self.cfg.max_replay_transitions:
            old,_=self.episodes.pop(0);self.steps-=len(old.actions)
    def _sample(self,pool,n):
        if n==0:return []
        total=sum(len(e.actions) for e in pool)
        if not total:raise ValueError('no transitions')
        limits=np.cumsum([len(e.actions) for e in pool]);samples=[]
        for i in self.rng.integers(0,total,n):
            j=int(np.searchsorted(limits,i,side='right'));offset=int(i-(limits[j-1] if j else 0));samples.append((pool[j],offset))
        return samples
    def sample(self,n=None):
        n=n or self.cfg.batch_size;demos=[e for e,d in self.episodes if d];online=[e for e,d in self.episodes if not d]
        nd=round(n*self.cfg.demo_fraction) if demos and online else n if demos else 0
        rows=self._sample(demos,nd)+self._sample(online,n-nd);self.rng.shuffle(rows)
        keys=list(OBS_KEYS);cache_hash=None
        if all('visual_maps' in e.observations for e,i in rows):
            hashes={e.metadata['visual_cache_backbone_sha256'] for e,i in rows}
            if len(hashes)!=1:raise ValueError('mixed visual backbones in cache')
            cache_hash=next(iter(hashes));keys.append('visual_maps')
        reference_hash=None
        if all('reference_action' in e.observations for e,i in rows):
            hashes={e.metadata.get('policy_reference_cache_sha256') for e,i in rows}
            if len(hashes)!=1 or None in hashes:raise ValueError('mixed policy reference cache')
            reference_hash=next(iter(hashes));keys.append('reference_action')
        return dict(obs={k:np.stack([e.observations[k][i] for e,i in rows]) for k in keys},
                    next_obs={k:np.stack([e.observations[k][i+1] for e,i in rows]) for k in keys},
                    action=np.stack([e.actions[i] for e,i in rows]),reward=np.array([e.rewards[i] for e,i in rows],np.float32)[:,None],
                    bootstrap=np.array([not e.terminated[i] for e,i in rows],np.float32)[:,None],
                    discount=np.array([self.cfg.gamma**((e.metadata['timestamps_ns'][i+1]-e.metadata['timestamps_ns'][i])/1e9*self.cfg.hz) for e,i in rows],np.float32)[:,None],
                    human=np.array([e.human[i] for e,i in rows],bool)[:,None],visual_cache_backbone_sha256=cache_hash,
                    policy_reference_cache_sha256=reference_hash)
