"""SAC extension of the trained stereo BC, preserving old model versions."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from omi_hil_rl.hil.config import HILConfig
from omi_hil_rl.hil.networks import Actor,Encoder,SAC

VERSION='omi-hil-sac-stereo-residual-v1'


class StereoConfig(HILConfig):
    def __init__(self,base,size=128):
        super().__init__(**base)
        if type(size) is not int or size<8:raise ValueError('invalid stereo geometry size')
        self.geometry_size=size

    def replay_contract(self):
        contract=super().replay_contract()
        contract['observation_contract']='hil-native-stereo-ready-current9stack-v1-'+self.transport
        contract['observations']['stereo_geometry']=dict(shape=[10,2,self.geometry_size,self.geometry_size],dtype='float32',low=0.,high=1.)
        contract['stereo_reference_semantics']='observation_time is actual complete-perception availability; camera_window_reference_ns retains original capture lattice'
        contract['stereo_minimum_current_roi_valid_fraction']=.1
        return contract


class StereoEncoder(nn.Module):
    def __init__(self,recipe):
        super().__init__();self.recipe=deepcopy(recipe);spec=recipe['stereo_geometry']
        self.base=Encoder(recipe)
        self.size=spec['size']
        self.register_buffer('geometry_mean',torch.tensor(float(spec['mean'])))
        self.register_buffer('geometry_std',torch.tensor(float(spec['std'])))
        if not self.geometry_std>0:raise ValueError('invalid geometry normalization')
        self.geometry=nn.Sequential(nn.Conv2d(2,16,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),
            nn.Flatten(),nn.Linear(512,32),nn.ReLU())
        self.adapter=nn.Sequential(nn.Linear(458,128),nn.ReLU(),nn.Linear(128,128))
        self.eval()

    @property
    def model(self):return self.base.model

    def initialize_pretrained(self,weights):self.base.initialize_pretrained(weights)

    def forward(self,obs):
        base=self.base(obs);packed=obs['stereo_geometry'].float()
        if packed.shape[1:]!=(10,2,self.size,self.size):raise ValueError('stereo RL input shape mismatch')
        if not torch.isfinite(packed).all():raise ValueError('nonfinite stereo RL input')
        coverage=packed[:,:,1:2]
        if (coverage<0).any() or (coverage>1).any():raise ValueError('invalid stereo coverage')
        values=torch.where(coverage>0,(packed[:,:,:1]-self.geometry_mean)/self.geometry_std,0.).clamp(-10.,10.)
        valid=(coverage.flatten(2).sum(-1)>0)&obs['history_mask'].bool()
        encoded=self.geometry(torch.cat((values,coverage),2).flatten(0,1)).reshape(len(base),10,32)
        encoded=encoded*valid[:,:,None]
        return base+self.adapter(torch.cat((base,encoded.flatten(1),valid.float()),-1))


class StereoSAC(SAC):
    model_version=VERSION

    def __init__(self,recipe,contract,*,train_geometry_encoder=True,**kwargs):
        if 'stereo_geometry' not in recipe or 'stereo_geometry' not in contract['observations']:
            raise ValueError('stereo SAC requires explicit recipe and observation geometry')
        if kwargs.get('image_augmentation',False):raise ValueError('independent RGB crop would misalign stereo; disable image_augmentation')
        kwargs['image_augmentation']=False
        self.train_geometry_encoder=bool(train_geometry_encoder)
        if self.train_geometry_encoder and not kwargs.get('freeze_encoder',False):
            raise ValueError('stereo selective learning requires protected frozen visual encoder')
        super().__init__(recipe,contract,**kwargs)

    def create_encoder(self,recipe):return StereoEncoder(recipe)

    def trainable_encoder_modules(self):
        modules=super().trainable_encoder_modules()
        if self.train_geometry_encoder:modules.extend((self.actor.encoder.geometry,self.actor.encoder.adapter))
        return modules

    def checkpoint(self):
        state=super().checkpoint();state['hyperparameters']['train_geometry_encoder']=self.train_geometry_encoder
        return state

    def update(self,*args,**kwargs):
        result=super().update(*args,**kwargs)
        result['geometry_encoder_trainable']=self.train_geometry_encoder and not result['critic_warmup']
        return result


def actor_from_bc(state,config,device='cpu'):
    if state.get('training_method')!='stereo_behavior_cloning' or state.get('mode')!='stereo':
        raise ValueError('requires trained stereo BC, not RGB control or old actor')
    recipe=deepcopy(state['base_identity']['recipe'])
    recipe['stereo_geometry']=dict(size=state['geometry_shape'][-1],**state['geometry_normalization'])
    actor=Actor(recipe,StereoEncoder(recipe)).to(device).eval();mapped={}
    for key,value in state['model'].items():
        if key.startswith('base.encoder.'):dest='encoder.base.'+key[len('base.encoder.'):]
        elif key.startswith('base.head.'):dest='head.'+key[len('base.head.'):]
        else:dest='encoder.'+key
        mapped[dest]=value
    actor.load_state_dict(mapped,strict=True)
    return actor,recipe,dict(version=VERSION,recipe=recipe,contract=config.replay_contract(),
        actor=actor.state_dict(),updates=0,training_method='behavior_cloning',source_training_method='stereo_behavior_cloning')


def load_actor(path,contract,device='cpu'):
    state=torch.load(path,map_location=device,weights_only=True)
    if state['version']!=VERSION or state['contract']!=contract:raise ValueError('stereo RL checkpoint/contract mismatch')
    actor=Actor(state['recipe'],StereoEncoder(state['recipe'])).to(device).eval()
    actor.load_state_dict(state['actor'],strict=True)
    return actor,state['updates'],state['recipe']
