"""Action centers for SB3's Gaussian PPO and squashed Gaussian SAC policies."""
import math

import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.sac.policies import SACPolicy

from .flow_matching import ActionFlow, network


class InsertionCenter(nn.Module):
    def __init__(self, features, actions, use_flow, pre_squash):
        super().__init__()
        self.actions = actions
        self.use_flow = use_flow
        self.pre_squash = pre_squash
        self.net = ActionFlow(features - actions, actions) if use_flow else network(features, actions)

    def forward(self, features):
        if self.use_flow:
            state, noise = features[:, :-self.actions], features[:, -self.actions:]
            center = self.net(state, noise).clamp(-1 + 1e-6, 1 - 1e-6)
            # SAC applies tanh after sampling. Invert it here to preserve the IL center.
            return torch.atanh(center) if self.pre_squash else center
        raw = self.net(features)
        return raw if self.pre_squash else raw.tanh()


class InsertionPPOPolicy(ActorCriticPolicy):
    def __init__(self, *args, use_flow=False, **kwargs):
        self.use_flow = use_flow
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = InsertionCenter(self.mlp_extractor.latent_dim_pi, self.action_space.shape[0],
                                          self.use_flow, pre_squash=False)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class InsertionSACPolicy(SACPolicy):
    def __init__(self, *args, use_flow=False, **kwargs):
        self.use_flow = use_flow
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor=None):
        actor = super().make_actor(features_extractor)
        actor.mu = InsertionCenter(actor.features_dim, self.action_space.shape[0],
                                   self.use_flow, pre_squash=True).to(self.device)
        nn.init.zeros_(actor.log_std.weight)
        nn.init.constant_(actor.log_std.bias, math.log(.12))
        return actor
