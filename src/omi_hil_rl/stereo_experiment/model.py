"""Separate residual-fusion stereo BC actor; no legacy model class is edited."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch
from torch import nn

from omi_hil_rl.hil.networks import Actor,VERSION as BASE_VERSION

VERSION='omi-stereo-residual-bc-v1'


class StereoResidualPolicy(nn.Module):
    def __init__(self,base_state,*,geometry_mean,geometry_std,mode='stereo',size=128):
        super().__init__()
        if base_state['version']!=BASE_VERSION or mode not in ('stereo','rgb_control'):
            raise ValueError('expected verified legacy actor and explicit stereo/control mode')
        if geometry_std<=0 or size<8:raise ValueError('invalid geometry normalization/size')
        self.base_recipe=deepcopy(base_state['recipe']);self.base_contract=deepcopy(base_state['contract'])
        self.base=Actor(self.base_recipe);self.base.load_state_dict(base_state['actor'],strict=True)
        self.mode,self.size=mode,size
        self.register_buffer('geometry_mean',torch.tensor(float(geometry_mean)))
        self.register_buffer('geometry_std',torch.tensor(float(geometry_std)))
        self.geometry=nn.Sequential(nn.Conv2d(2,16,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
            nn.Flatten(),nn.Linear(32*4*4,32),nn.ReLU())
        self.adapter=nn.Sequential(nn.Linear(128+10*32+10,128),nn.ReLU(),nn.Linear(128,128))
        nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)
        self.eval()

    def forward(self,observation):
        base=self.base.encoder(observation)
        packed=observation['stereo_geometry'].float()
        if packed.ndim!=5 or packed.shape[1:]!=(10,2,self.size,self.size):
            raise ValueError('expected stereo geometry [B,10,2,H,W]')
        if not torch.isfinite(packed).all():raise ValueError('nonfinite stereo input')
        coverage=packed[:,:,1:2]
        if (coverage<0).any() or (coverage>1).any():raise ValueError('invalid stereo coverage')
        values=torch.where(coverage>0,(packed[:,:,:1]-self.geometry_mean)/self.geometry_std,0.)
        values=values.clamp(-10.,10.)
        frame_valid=(coverage.flatten(2).sum(-1)>0)&observation['history_mask'].bool()
        geometry=torch.cat((values,coverage),dim=2)
        if self.mode=='rgb_control':
            geometry=torch.zeros_like(geometry);frame_valid=torch.zeros_like(frame_valid)
        encoded=self.geometry(geometry.flatten(0,1)).reshape(len(base),10,32)
        encoded=encoded*frame_valid[:,:,None]
        delta=self.adapter(torch.cat((base,encoded.flatten(1),frame_valid.float()),dim=-1))
        mean,_=self.base.head(base+delta).chunk(2,-1)
        return mean.tanh()


def state_dict_checkpoint(model,base_state,dataset,*,updates,epoch):
    return dict(version=VERSION,training_method='stereo_behavior_cloning',mode=model.mode,
        updates=updates,epoch=epoch,model=model.state_dict(),
        base_identity={k:base_state[k] for k in ('version','recipe','contract')},
        base_checkpoint_sha256=dataset['base_checkpoint_sha256'],
        geometry_shape=dataset['geometry_shape'],geometry_normalization=dataset['geometry_normalization'],
        dataset_fingerprint=dataset['fingerprint'],not_for_autonomous_deployment=True,
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        deployment='offline BC prototype; requires a separate stereo live transport and replay contract')


def restore(checkpoint):
    if checkpoint.get('version')!=VERSION:raise ValueError('not a stereo experiment checkpoint')
    # Base parameters will immediately be restored from the full new state.
    identity=checkpoint['base_identity'];base=Actor(identity['recipe'])
    base_state=dict(identity,actor=base.state_dict())
    norm=checkpoint['geometry_normalization']
    model=StereoResidualPolicy(base_state,geometry_mean=norm['mean'],geometry_std=norm['std'],
        mode=checkpoint['mode'],size=checkpoint['geometry_shape'][-1])
    model.load_state_dict(checkpoint['model'],strict=True)
    return model.eval()
