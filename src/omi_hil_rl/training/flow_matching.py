"""Conditional action flow with demonstration pretraining and online Q-guided fine-tuning."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                         nn.Linear(96, outputs))


class ActionFlow(nn.Module):
    def __init__(self, observations, actions, steps=5):
        super().__init__()
        if steps < 1:
            raise ValueError("at least one Euler step is required")
        self.actions, self.steps = actions, steps
        self.endpoint = network(observations + actions + 1, actions)

    def velocity(self, obs, x, t):
        # Straight conditional path x(t) = (1-t) z + t a, parameterized by its endpoint.
        endpoint = self.endpoint(torch.cat((obs, x, t), dim=-1))
        return (endpoint - x) / (1 - t)

    def matching_loss(self, obs, action):
        noise = torch.randn_like(action)
        t = torch.rand_like(action[:, :1])
        x = (1 - t) * noise + t * action
        # Equivalent to (1-t)^2 * ||velocity - (action-noise)||^2.
        # Cancel the denominator algebraically, including for times very close to 1.
        return F.mse_loss(self.endpoint(torch.cat((obs, x, t), dim=-1)), action)

    def forward(self, obs, noise=None):
        x = obs.new_empty((len(obs), self.actions)).normal_() if noise is None else noise
        for index in range(self.steps):
            t = obs.new_full((len(obs), 1), index / self.steps)
            x = x + self.velocity(obs, x, t) / self.steps
        return x.clamp(-1., 1.)


class FlowActorCritic:
    """Twin TD critics; actor differentiates Q through the entire Euler sampler."""
    def __init__(self, actor, observations, q_weight=.05, discount=.98):
        if not 0 <= discount <= 1:
            raise ValueError("discount must be in [0, 1]")
        self.discount = discount
        self.actor = actor
        self.critics = nn.ModuleList([network(observations + actor.actions, 1) for _ in range(2)])
        self.critics.to(next(actor.parameters()).device)
        self.imitation = deepcopy(actor).requires_grad_(False)
        self.target_q = deepcopy(self.critics).requires_grad_(False)
        self.target_actor = deepcopy(actor).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-4)
        self.q_opt = torch.optim.Adam(self.critics.parameters(), lr=3e-4)
        self.q_weight = q_weight

    @staticmethod
    def values(critics, obs, action):
        inputs = torch.cat((obs, action), dim=-1)
        return torch.cat([critic(inputs) for critic in critics], dim=1)

    def update(self, batch, demonstrations):
        obs, action, reward, next_obs, terminated = batch
        with torch.no_grad():
            next_q = self.values(self.target_q, next_obs, self.target_actor(next_obs)).amin(1, keepdim=True)
            target = reward + self.discount * (1 - terminated) * next_q
        estimates = self.values(self.critics, obs, action)
        q_loss = F.smooth_l1_loss(estimates, target.expand_as(estimates))
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        self.critics.requires_grad_(False)
        noise = obs.new_empty((len(obs), self.actor.actions)).normal_()
        action = self.actor(obs, noise)
        value = self.values(self.critics, obs, action).amin(1).mean()
        anchor = F.mse_loss(action, self.imitation(obs, noise))
        matching = self.actor.matching_loss(*demonstrations)
        loss = matching + anchor - self.q_weight * value
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()
        self.critics.requires_grad_(True)
        with torch.no_grad():
            for target_net, online in [(self.target_q, self.critics), (self.target_actor, self.actor)]:
                for target_p, p in zip(target_net.parameters(), online.parameters()):
                    target_p.lerp_(p, .01)
        return dict(critic_loss=q_loss.item(), demo_matching_loss=matching.item(), policy_q=value.item(), il_anchor_loss=anchor.item())
