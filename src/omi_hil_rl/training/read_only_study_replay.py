"""Shared read-only view of a completed study replay, with writer exclusion."""
import fcntl
import json
from pathlib import Path
from threading import RLock

import numpy as np
import torch
from stable_baselines3.common.type_aliases import DictReplayBufferSamples


class ReadOnlyStudyReplay:
    def __init__(self,directory,contract):
        self.directory=Path(directory);self.buffer=self;self._lock=RLock();self._arrays={}
        self.owner=(self.directory/'writer.lock').open('rb')
        try:
            fcntl.flock(self.owner,fcntl.LOCK_SH|fcntl.LOCK_NB)
            actual=json.loads((self.directory/'transition_contract.json').read_text())
            if actual!=contract:raise ValueError('read-only study contract mismatch')
            manifest=json.loads((self.directory/'manifest.json').read_text())
            if not manifest.get('clean'):raise ValueError('read-only view requires clean checkpoint')
            self.buffer_size=manifest['capacity'];self._size=self.buffer_size if manifest['full'] else manifest['pos']
            for name,spec in manifest['arrays'].items():
                if not name.replace('_','').isalnum():raise ValueError('invalid array name')
                array=np.load(self.directory/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                if list(array.shape)!=spec['shape'] or array.dtype.str!=spec['dtype']:raise ValueError('array schema mismatch')
                self._arrays[name]=array
            self.observations={key:self._arrays[f'observations_{i}'] for i,key in enumerate(manifest['observations'])}
            self.next_observations={key:self._arrays[f'next_observations_{i}'] for i,key in enumerate(manifest['observations'])}
            for name in ['actions','rewards','dones','timeouts','online_mask','human_mask']:setattr(self,name,self._arrays[name])
        except BaseException:
            self.close();raise

    def size(self):return self._size

    def sample(self,count):
        eligible=np.flatnonzero(self.online_mask[:self._size])
        ids=np.random.choice(eligible,count,replace=True)
        return DictReplayBufferSamples(observations={k:torch.from_numpy(v[ids,0].copy()) for k,v in self.observations.items()},
            next_observations={k:torch.from_numpy(v[ids,0].copy()) for k,v in self.next_observations.items()},
            actions=torch.from_numpy(self.actions[ids,0].copy()),rewards=torch.from_numpy(self.rewards[ids,0,None].copy()),
            dones=torch.from_numpy((self.dones[ids,0]*(1-self.timeouts[ids,0]))[:,None].copy()))

    def close(self):
        for a in self._arrays.values():a._mmap.close()
        self._arrays={}
        if not self.owner.closed:self.owner.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
