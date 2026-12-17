"""Three-view 10-frame visual history, 100 Hz A-state and native tactile BC."""
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..networks import ResNet18
from ..timing import check_host_timing
from . import PERIOD_NS, SCHEMA, STATE_DIM, WINDOW
from .layout import PITCH_INPUT


def summarize(rnn, sequence, valid):
    """GRU only sees real ticks first; read its output at the final real tick."""
    steps = sequence.size(1)
    indices = torch.arange(steps, device=sequence.device).expand_as(valid)
    order = torch.where(valid, indices, indices + steps).argsort(1)
    packed = sequence.gather(1, order.unsqueeze(-1).expand_as(sequence))
    hidden = rnn(packed)[0]
    last = (valid.sum(1)-1).clamp_min(0)
    return hidden[torch.arange(len(hidden), device=hidden.device), last] * valid.any(1, keepdim=True)



def last_sample(mask,axis):
    # For each signal channel, keep only the newest valid subinterval.
    reverse=mask.flip([axis])
    return (reverse & (reverse.int().cumsum(axis)==1)).flip([axis])


class MultiratePolicy(nn.Module):
    def __init__(self, pitch_input=False):
        super().__init__()
        self.pitch_input = pitch_input
        self.single_image = False
        self.state_last_only = False
        self.backbone = ResNet18().requires_grad_(False).eval()
        self.views = nn.ModuleList([nn.Sequential(nn.Conv2d(512,32,1), nn.Flatten(),
            nn.Linear(512,128), nn.LayerNorm(128), nn.SiLU()) for _ in range(3)])
        self.visual_gru = nn.GRU(384,128,batch_first=True)
        # Only left padding: convolution at slot j has no access to j+1.
        self.native = nn.Sequential(nn.ConstantPad1d((2,0),0),nn.Conv1d(STATE_DIM*2,64,3),
                                    nn.SiLU(),nn.ConstantPad1d((2,0),0),nn.Conv1d(64,64,3),nn.SiLU())
        self.state_gru = nn.GRU(128,128,batch_first=True)
        self.touch = nn.Sequential(nn.Conv2d(10,16,3,2,1),nn.GroupNorm(4,16),nn.SiLU(),
                                   nn.Conv2d(16,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),
                                   nn.AdaptiveAvgPool2d((2,3)),nn.Flatten(),nn.Linear(192,32),nn.LayerNorm(32),nn.SiLU())
        self.touch_gru = nn.GRU(32,32,batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(322 if pitch_input else 320,256),nn.LayerNorm(256),nn.SiLU(),
                                  nn.Linear(256,128),nn.SiLU(),nn.Linear(128,6),nn.Tanh())
        self.register_buffer('state_mean',torch.zeros(STATE_DIM))
        self.register_buffer('state_std',torch.ones(STATE_DIM))
        self.register_buffer('touch_mean',torch.zeros(2,5))
        self.register_buffer('touch_std',torch.ones(2,5))
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1))
        self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1))

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def maps(self,rgb):
        """[N,view,C,H,W] archived A-region RGB -> frozen per-view maps."""
        if rgb.dtype!=torch.uint8 or rgb.shape[1:]!=(3,3,128,128):
            raise ValueError('expected wrist, head_left, head_right uint8 RGB')
        x=rgb.flatten(0,1).float()/255.
        return self.backbone((x-self.rgb_mean)/self.rgb_std).reshape(-1,3,512,4,4)

    def project(self,maps):
        return torch.cat([projection(maps[:,i]) for i,projection in enumerate(self.views)],dim=-1)

    def state_features(self,state,mask):
        # state [...,10,25]. Preserve bool trust (the final dimension) as 0/1.
        if self.state_last_only:
            mask = last_sample(mask,-2)
        x=torch.where(mask,((state-self.state_mean)/self.state_std).clamp(-10,10),0.)
        seq=torch.cat((x,mask.float()),-1).reshape(-1,10,2*STATE_DIM)
        h=self.native(seq.transpose(1,2)).transpose(1,2)
        valid=mask.any(-1).reshape(-1,10,1)
        mean=(h*valid).sum(1)/valid.sum(1).clamp_min(1)
        last=torch.where(valid.squeeze(-1),torch.arange(10,device=h.device),-1).amax(1)
        recent=h[torch.arange(len(h),device=h.device),last.clamp_min(0)]*(last>=0)[:,None]
        return torch.cat((mean,recent),-1).reshape(*state.shape[:-2],128)

    def touch_features(self,touch,mask):
        # [batch, three chronological subintervals, two fingers, five channels, H,W].
        norm=(touch-self.touch_mean[...,None,None])/self.touch_std[...,None,None]
        m=mask[...,None,None]
        field=torch.cat((torch.where(m,norm.clamp(-10,10),0.),m.expand_as(touch).float()),3)
        h=self.touch(field.reshape(-1,10,16,24)).reshape(-1,3,2,32).transpose(1,2)
        valid=mask.any(-1).transpose(1,2).reshape(-1,3)
        return summarize(self.touch_gru,h.reshape(-1,3,32),valid).reshape(-1,64)

    def fusion_input(self,visual,state_features,touch,touch_mask,history_mask):
        if self.single_image:
            vision = self.visual_gru(visual[:, -1:])[0][:, 0]
        else:
            vision = summarize(self.visual_gru,visual,history_mask)
        state=summarize(self.state_gru,state_features,history_mask)
        return torch.cat((vision,state,self.touch_features(touch,touch_mask)),-1)

    def action(self,visual,state_features,touch,touch_mask,history_mask,pitch_features=None):
        inputs = self.fusion_input(visual,state_features,touch,touch_mask,history_mask)
        if self.pitch_input:
            if pitch_features is None or pitch_features.shape != (len(inputs), 2):
                raise ValueError('measured A-axis pitch and its 0.5 s change are required')
            inputs = torch.cat((inputs, pitch_features), dim=-1)
        return self.fuse(inputs)

    def from_maps(self,maps,state,state_mask,touch,touch_mask,history_mask,pitch_features=None):
        b,t=history_mask.shape
        visual=self.project(maps.flatten(0,1)).reshape(b,t,384)
        return self.action(visual,self.state_features(state,state_mask),touch,touch_mask,history_mask,pitch_features)

    def forward(self,rgb,state,state_mask,touch,touch_mask,history_mask,pitch_features=None):
        b,t=history_mask.shape
        return self.from_maps(self.maps(rgb.flatten(0,1)).reshape(b,t,3,512,4,4),
                              state,state_mask,touch,touch_mask,history_mask,pitch_features)


class CachedPolicy:
    """Streaming inference on prepared sensor ticks. No SDK or transport. Output is normalized A action."""
    def __init__(self,model,device='cpu'):
        self.model=model.to(device).eval()
        self.device=device
        self.history=deque(maxlen=WINDOW)
        if model.pitch_input:
            from attention_insertion.geometry.corrected_fk import CorrectedArm
            self.pitch_arm = CorrectedArm()
        self.pitch_history = deque(maxlen=5)
        self.context=None
        self.contract={}
        self.last=None

    @classmethod
    def load(cls,path,device='cpu'):
        pack=torch.load(path,map_location='cpu',weights_only=True)
        if pack.get('architecture')=='stereo_spatial_v1':
            from .stereo_spatial import StereoSpatialCachedPolicy
            return StereoSpatialCachedPolicy.load(path,device)
        if pack.get('architecture')=='stereo_tacformer_v1':
            from .stereo_tacformer import StereoTacFormerCachedPolicy
            return StereoTacFormerCachedPolicy.load(path,device)
        if pack['schema']!=SCHEMA:
            raise ValueError('wrong multirate policy contract')
        pitch_contract = pack['contract'].get('pitch_input')
        if pitch_contract not in (None, PITCH_INPUT):
            raise ValueError('unknown pitch input contract')
        model=MultiratePolicy(pitch_input=pitch_contract is not None)
        model.load_state_dict(pack['model'],strict=True)
        model.single_image = pack['contract'].get('single_image', False)
        model.state_last_only = pack['contract'].get('last_only', False)
        policy=cls(model,device)
        policy.contract=pack['contract']
        return policy

    def reset(self):
        self.history.clear()
        self.pitch_history.clear()
        self.last=None
        self.context=None

    def warm_up(self):
        """Exercise all history lengths before opening live inputs, then discard the fixture."""
        rgb = np.zeros((3,3,128,128),np.uint8)
        state = np.zeros((10,STATE_DIM),np.float32)
        touch = np.zeros((3,2,5,16,24),np.float32)
        sm = np.ones(state.shape,bool)
        tm = np.ones(touch.shape[:3],bool)
        try:
            for i in range(1,WINDOW+1):
                stamp = i*PERIOD_NS
                self.step(('warmup',),stamp,[stamp]*3,rgb,state,sm,touch,tm,pitch_deg=0.)
        finally:
            self.reset()

    @torch.inference_mode()
    def step(self,context,anchor,camera_ns,rgb,state,state_mask,touch,touch_mask,*,pitch_deg=None):
        """context identifies run, episode, grasp AND tare. Reset on every boundary or dropped tick."""
        if context!=self.context:
            self.reset()
        if self.last is not None and anchor<=self.last:
            raise ValueError('duplicate or out-of-order tick')
        if self.last is not None and abs(anchor-self.last-PERIOD_NS)>PERIOD_NS//2:
            self.reset()
        if state.shape!=(10,STATE_DIM) or touch.shape!=(3,2,5,16,24):
            raise ValueError('invalid native-state or tactile tick shape')
        if state_mask.shape!=state.shape or touch_mask.shape!=(3,2,5):
            raise ValueError('invalid validity masks')
        if not np.isfinite(state[np.asarray(state_mask,bool)]).all() or not np.isfinite(touch).all():
            raise ValueError('nonfinite native input')
        # Check the timestamp of the newest valid feedback bin, conservatively using its left edge.
        slots=np.flatnonzero(np.asarray(state_mask)[:,12:18].all(1))
        if not len(slots):
            raise ValueError('missing tracking feedback')
        feedback_ns=anchor-PERIOD_NS+int(slots[-1])*10_000_000
        check_host_timing(anchor_ns=anchor,camera_ns=camera_ns,feedback_ns=feedback_ns,
                          camera_valid=[True]*3,grasp_version=context,expected_grasp_version=context)
        tensor=lambda v:torch.as_tensor(v,device=self.device).unsqueeze(0)
        vis=self.model.project(self.model.maps(tensor(rgb)))
        sm=tensor(state_mask).bool()
        low=self.model.state_features(tensor(state),sm)
        # Commit only after all new inputs were validated and encoded.
        history=[*self.history,(vis,low)][-WINDOW:]
        v,s=map(lambda seq:torch.stack(seq,1),zip(*history))
        valid=torch.ones((1,len(history)),device=self.device,dtype=torch.bool)
        pitch_features = None
        if self.model.pitch_input:
            if pitch_deg is None or not np.isfinite(pitch_deg) or abs(pitch_deg) > 90:
                raise ValueError('invalid measured A-axis elevation')
            delta = 0.
            if self.pitch_history and self.pitch_history[0][0] == anchor - 5 * PERIOD_NS:
                delta = pitch_deg - self.pitch_history[0][1]
            pitch_features = tensor(np.array([pitch_deg / 5., delta], dtype=np.float32))
        action=self.model.action(v,s,tensor(touch),tensor(touch_mask).bool(),valid,pitch_features)[0]
        if not torch.isfinite(action).all():
            raise ValueError('nonfinite action')
        self.history.append((vis,low))
        if self.model.pitch_input:
            self.pitch_history.append((anchor, pitch_deg))
        self.context=context
        self.last=anchor
        return action.cpu().numpy()
