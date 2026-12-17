"""Shared squashed Gaussian and matched-budget PPO, GRPO and SAC waypoint updates."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F
from .flow_matching import network
from .flow_grpo import group_advantages
from .insertion_sb3_policies import InsertionCenter


class WaypointGaussian(nn.Module):
    def __init__(self, use_flow, std):
        super().__init__()
        self.features = 22 + (30 if use_flow else 0)
        self.center = InsertionCenter(self.features, 30, use_flow, pre_squash=True)
        self.log_std = nn.Parameter(torch.tensor(std * 5, dtype=torch.float32).log())

    def initialize(self, old):
        # The extra sensor input follows the 21 original task features, before noise and flow time.
        source = dict(old.state_dict())
        first = "endpoint.0.weight" if self.center.use_flow else "0.weight"
        w = source[first]
        source[first] = torch.cat((w[:, :21], w.new_zeros((len(w), 1)), w[:, 21:]), dim=1)
        self.center.net.load_state_dict(source)

    def normal(self, states):
        return torch.distributions.Normal(self.center(states), self.log_std.clamp(-6., .5).exp())

    def sample(self, states):
        dist = self.normal(states)
        raw = dist.rsample()
        # Stable tanh Jacobian, summed over all 30 action components.
        jac = 2 * (math.log(2.) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (dist.log_prob(raw) - jac).sum(1, keepdim=True)


class OnPolicyUpdate:
    def __init__(self, actor, settings, use_groups):
        self.actor, self.cfg, self.use_groups = actor, settings, use_groups
        self.opt = torch.optim.Adam(actor.parameters(), lr=settings["lr"])
        if not use_groups:
            self.value = network(actor.features, 1)
            self.vopt = torch.optim.Adam(self.value.parameters(), lr=settings["critic_lr"])

    def update(self, data, horizon, group_size):
        s, raw, old_logp, reward = (data[k] for k in ("obs","raw","logp","reward"))
        r = reward.reshape(-1, horizon)
        cfg = self.cfg
        with torch.no_grad():
            if self.use_groups:
                totals = r.sum(1).reshape(-1, group_size)
                grouped = torch.cat([group_advantages(g) for g in totals])
                advantages = grouped.repeat_interleave(horizon)
                if not advantages.any():
                    return dict(updates=0, varied_groups=0)
            else:
                values = self.value(s).reshape_as(r)
                bootstrap = torch.cat((values[:, 1:], torch.zeros_like(values[:, :1])), 1)
                delta = r + cfg["gamma"] * bootstrap - values
                adv = torch.empty_like(r)
                following = 0.
                for t in reversed(range(horizon)):
                    following = delta[:, t] + cfg["gamma"] * cfg["gae_lambda"] * following
                    adv[:, t] = following
                returns = (adv + values).flatten()
                advantages = (adv.flatten() - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        updates = 0
        epochs = cfg["grpo_epochs" if self.use_groups else "ppo_epochs"]
        for _ in range(epochs):
            for ids in torch.randperm(len(s)).split(cfg["batch"]):
                new = self.actor.normal(s[ids]).log_prob(raw[ids]).sum(-1)
                # Same invertible tanh map in old/new policies, so its Jacobian cancels in the ratio.
                ratio = (new - old_logp[ids, 0]).exp()
                a = advantages[ids]
                loss = -torch.minimum(ratio*a, ratio.clamp(1-cfg["clip"],1+cfg["clip"])*a).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite on-policy objective")
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), .5, error_if_nonfinite=True)
                self.opt.step()
                if not self.use_groups:
                    self.vopt.zero_grad()
                    F.mse_loss(self.value(s[ids])[:, 0], returns[ids]).backward()
                    nn.utils.clip_grad_norm_(self.value.parameters(), .5, error_if_nonfinite=True)
                    self.vopt.step()
                updates += 1
        log = dict(updates=updates)
        if self.use_groups:
            log["varied_groups"] = int((totals.amax(1) > totals.amin(1)).sum())
        return log


class SoftUpdate:
    def __init__(self, actor, cfg):
        self.actor, self.cfg = actor, cfg
        self.critics = nn.ModuleList([network(actor.features + 30, 1) for _ in range(2)])
        self.target = deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg["lr"])
        self.qopt = torch.optim.Adam(self.critics.parameters(), lr=cfg["critic_lr"])
        self.log_alpha = torch.tensor(math.log(cfg["sac_initial_entropy_coefficient"]), requires_grad=True)
        self.aopt = torch.optim.Adam([self.log_alpha], lr=cfg["lr"])
        self.replay = {}

    @staticmethod
    def values(nets, s, a):
        sa = torch.cat((s,a), 1)
        return torch.cat([q(sa) for q in nets], 1)

    def update(self, data, horizon, group_size):
        for k in ("obs","action","reward","next_obs","done"):
            self.replay[k] = torch.cat((self.replay[k], data[k])) if k in self.replay else data[k]
        for _ in range(self.cfg["sac_updates_per_round"]):
            ids = torch.randint(len(self.replay["obs"]), (self.cfg["batch"],))
            s,a,r,n,d = (self.replay[k][ids] for k in ("obs","action","reward","next_obs","done"))
            alpha = self.log_alpha.detach().exp()
            with torch.no_grad():
                na, lp = self.actor.sample(n)
                target = r + self.cfg["gamma"]*(1-d)*(self.values(self.target,n,na).amin(1,keepdim=True)-alpha*lp)
            estimates = self.values(self.critics,s,a)
            self.qopt.zero_grad()
            F.mse_loss(estimates,target.expand_as(estimates)).backward()
            self.qopt.step()
            self.critics.requires_grad_(False)
            action, lp = self.actor.sample(s)
            loss = (alpha*lp - self.values(self.critics,s,action).amin(1,keepdim=True)).mean()
            self.actor_opt.zero_grad()
            loss.backward()
            self.actor_opt.step()
            self.critics.requires_grad_(True)
            self.aopt.zero_grad()
            (-(self.log_alpha * (lp.detach() - action.shape[1])).mean()).backward()
            self.aopt.step()
            with torch.no_grad():
                for x,y in zip(self.target.parameters(), self.critics.parameters()):
                    x.lerp_(y,self.cfg["sac_tau"])
        return dict(updates=self.cfg["sac_updates_per_round"], alpha=self.log_alpha.exp().item())
