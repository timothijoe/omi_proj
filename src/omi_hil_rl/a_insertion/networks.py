"""Fresh multimodal architecture. No legacy RL network/checkpoint imports.

A shared frozen ImageNet ResNet18 retains a 4x4 spatial map; each camera has
its own projection. Low-dimensional history uses a bounded-window GRU.
"""
from pathlib import Path
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

class BasicBlock(nn.Module):
    expansion=1
    def __init__(self,inp,out,stride=1):
        super().__init__();self.conv1=nn.Conv2d(inp,out,3,stride,1,bias=False);self.bn1=nn.BatchNorm2d(out)
        self.relu=nn.ReLU();self.conv2=nn.Conv2d(out,out,3,1,1,bias=False);self.bn2=nn.BatchNorm2d(out)
        self.downsample=nn.Sequential(nn.Conv2d(inp,out,1,stride,bias=False),nn.BatchNorm2d(out)) if stride!=1 or inp!=out else None
    def forward(self,x):
        y=self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(y+(x if self.downsample is None else self.downsample(x)))

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__();self.conv1=nn.Conv2d(3,64,7,2,3,bias=False);self.bn1=nn.BatchNorm2d(64);self.relu=nn.ReLU();self.maxpool=nn.MaxPool2d(3,2,1)
        self.layer1=nn.Sequential(BasicBlock(64,64),BasicBlock(64,64))
        self.layer2=nn.Sequential(BasicBlock(64,128,2),BasicBlock(128,128))
        self.layer3=nn.Sequential(BasicBlock(128,256,2),BasicBlock(256,256))
        self.layer4=nn.Sequential(BasicBlock(256,512,2),BasicBlock(512,512))
    def forward(self,x):
        x=self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

class Encoder(nn.Module):
    def __init__(self,cfg,*,backbone_path=None,synthetic=False,restoring=False):
        super().__init__();self.cfg=cfg;self.synthetic=bool(synthetic);self.backbone_hash=None
        if synthetic:
            layers=[];inp=3
            for out in [16,32,64,64]:layers.extend([nn.Conv2d(inp,out,3,2,1),nn.GroupNorm(8,out),nn.SiLU()]);inp=out
            self.backbone=nn.Sequential(*layers);channels=64
        else:
            if backbone_path is None and not restoring:raise ValueError('real encoder requires explicit public ImageNet checkpoint; no silent random vision')
            self.backbone=ResNet18();channels=512
            if backbone_path is not None:
                path=Path(backbone_path);self.backbone_hash=hashlib.sha256(path.read_bytes()).hexdigest()
                state=torch.load(path,map_location='cpu',weights_only=True)
                state={k:v for k,v in state.items() if not k.startswith('fc.')}
                self.backbone.load_state_dict(state,strict=True)
        self.backbone.requires_grad_(False);self.backbone.eval()
        self.views=nn.ModuleList([nn.Sequential(nn.Conv2d(channels,32,1),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(512,128),nn.LayerNorm(128),nn.SiLU()) for _ in range(3)])
        self.touch=nn.Sequential(nn.Conv2d(cfg.tactile_channels*2,16,3,2,1),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),nn.AdaptiveAvgPool2d((2,3)),nn.Flatten(),nn.Linear(192,32),nn.LayerNorm(32),nn.SiLU())
        self.low=nn.Sequential(nn.Linear(cfg.state_dim*2,128),nn.LayerNorm(128),nn.SiLU())
        self.temporal=nn.GRU(128,128,batch_first=True)
        self.fusion=nn.Sequential(nn.Linear(384+64+128,cfg.feature_dim),nn.LayerNorm(cfg.feature_dim),nn.SiLU())
        self.register_buffer('state_mean',torch.zeros(cfg.state_dim));self.register_buffer('state_std',torch.ones(cfg.state_dim))
        self.register_buffer('touch_mean',torch.zeros(2,cfg.tactile_channels));self.register_buffer('touch_std',torch.ones(2,cfg.tactile_channels))
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('rgb_std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self

    @torch.inference_mode()
    def frozen_visual(self,rgb):
        rgb=rgb.float()/255.;b,v,c,h,w=rgb.shape
        if (v,c)!=(3,3):raise ValueError('expected wrist/left/right RGB')
        return self.backbone((rgb.reshape(b*v,c,h,w)-self.rgb_mean)/self.rgb_std).reshape(b,v,-1,(h+31)//32,(w+31)//32) if not self.synthetic else self.backbone((rgb.reshape(b*v,c,h,w)-self.rgb_mean)/self.rgb_std).reshape(b,v,64,(h+15)//16,(w+15)//16)

    def forward(self,obs):
        b=obs['rgb'].shape[0]
        if 'visual_maps' in obs:maps=obs['visual_maps'].detach()
        else:
            # clone leaves inference mode, so trainable projections can save this tensor.
            maps=self.frozen_visual(obs['rgb']).clone()
        visual=torch.cat([p(maps[:,i]) for i,p in enumerate(self.views)],-1)
        mask=obs['state_mask'].bool();low=torch.where(mask,(obs['state']-self.state_mean)/self.state_std,0.).clamp(-10,10)
        low=self.low(torch.cat([low,mask.float()],-1));self.temporal.flatten_parameters();temporal=self.temporal(low)[1][-1]
        touch=obs['tactile'];tm=obs['tactile_mask'].bool();norm=(touch-self.touch_mean[None,:,:,None,None])/self.touch_std[None,:,:,None,None]
        norm=torch.where(tm[:,:,:,None,None],norm,0.).clamp(-10,10)
        masks=tm[:,:,:,None,None].expand_as(norm).float();signal=torch.cat([norm,masks],2)
        features=self.touch(signal.reshape(b*2,signal.shape[2],*signal.shape[-2:])).reshape(b,2,32)
        features=features*tm.any(-1)[:,:,None] # absent finger is absent, not a learned fake contact
        return self.fusion(torch.cat([visual,features.flatten(1),temporal],-1))

class Actor(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg.hidden_dim;self.log_std_max=cfg.actor_log_std_max
        self.body=nn.Sequential(nn.Linear(cfg.feature_dim,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.mean=nn.Linear(d,6);self.log_std=nn.Linear(d,6)
        nn.init.uniform_(self.mean.weight,-.003,.003);nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.log_std.weight);nn.init.constant_(self.log_std.bias,-2.3)
    def distribution(self,h):
        x=self.body(h);return torch.distributions.Normal(self.mean(x),self.log_std(x).clamp(-5,self.log_std_max).exp())
    def forward(self,h,*,deterministic=False):
        dist=self.distribution(h)
        if deterministic:return torch.tanh(dist.loc),None
        u=dist.rsample();a=torch.tanh(u)
        # Stable tanh Jacobian, normalized action entropy (not millimetres/radians).
        logp=(dist.log_prob(u)-2*(math.log(2)-u-F.softplus(-2*u))).sum(-1,keepdim=True)
        return a,logp

class Critics(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg.hidden_dim
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(cfg.feature_dim+6,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,1)) for _ in range(cfg.critics)])
    def forward(self,h,a):return torch.cat([q(torch.cat([h,a],-1)) for q in self.heads],-1)
