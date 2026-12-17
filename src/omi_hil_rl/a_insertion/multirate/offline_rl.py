"""Frozen multirate BC features for the existing ensemble SAC update. No robot I/O."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from ..learning import Learner
from ..networks import Actor
from .train import history_index
from .layout import pitch_features


class LatentInput(nn.Module):
    def forward(self, obs):
        return obs['latent']


class NativeGaussianActor(Actor):
    """The squashed mean is exactly the BC action before any gradient update."""
    def __init__(self, mean, log_std_max):
        nn.Module.__init__(self)
        self.body = nn.Identity()
        self.mean = deepcopy(mean)
        self.log_std = nn.Linear(mean.in_features, mean.out_features)
        self.log_std_max = log_std_max
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, min(-2.3, log_std_max))


class NativeSAC(Learner):
    def __init__(self, model, cfg, device):
        head = model.fuse[-2]
        if not isinstance(head, nn.Linear) or head.out_features != 6:
            raise ValueError('expected the six-axis pre-tanh BC head')
        self.cfg = replace(cfg, feature_dim=head.in_features)
        if not self.cfg.freeze_encoder or self.cfg.policy_reference_coefficient <= 0:
            raise ValueError('offline multirate candidate needs frozen features and a BC reference')
        self.device = torch.device(device)
        self.synthetic = False
        self._initialize_modules(self.cfg, LatentInput(), NativeGaussianActor(head,cfg.actor_log_std_max))
        self.reference_actor = deepcopy(self.actor).requires_grad_(False).eval()
        self.reference_encoder = LatentInput()
        self.execution_restriction = 'offline_native_sac_candidate'

    def deterministic_pack(self, original_pack, **provenance):
        """Export the deterministic mean for offline replay; not qualified to execute."""
        pack = dict(original_pack)
        pack['model'] = dict(original_pack['model'])
        pack['model']['fuse.5.weight'] = self.actor.mean.weight.detach().cpu().clone()
        pack['model']['fuse.5.bias'] = self.actor.mean.bias.detach().cpu().clone()
        pack['contract'] = dict(pack['contract'], role='offline_native_sac_candidate')
        pack.update(provenance, sac_updates=self.updates, sac_actor_updates=self.actor_updates)
        return pack


@torch.no_grad()
def encode_episode(model, data, device):
    """One independent episode, matching the right-aligned cached inference windows."""
    if np.any(np.diff(data['anchors']) != 100_000_000):
        raise ValueError('discontinuous native observation anchors')
    def tensor(k):
        return torch.as_tensor(data[k], device=device)
    visual = torch.cat([model.project(model.maps(x.to(device))) for x in torch.from_numpy(data['rgb']).split(32)])
    state = model.state_features(tensor('state'), torch.as_tensor(data['state_count'] > 0, device=device))
    touch, mask = tensor('touch'), torch.as_tensor(data['touch_count'] > 0, device=device)
    windows, valid = history_index(len(visual),device)
    pose = None
    if model.pitch_input:
        if 'pitch_deg' not in data:
            raise ValueError('re-export the original run to include measured pitch')
        pose = torch.as_tensor(pitch_features(data['pitch_deg'],data['anchors']),device=device)
    features = []
    for ix in torch.arange(len(visual),device=device).split(64):
        h = model.fusion_input(visual[windows[ix]],state[windows[ix]],touch[ix],mask[ix],valid[ix])
        if pose is not None:h=torch.cat((h,pose[ix]),dim=1)
        features.append(model.fuse[:-2](h))
    return torch.cat(features)
