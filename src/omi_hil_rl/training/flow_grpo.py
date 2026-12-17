"""Group-relative policy optimization on stochastic conditional-flow paths."""
import math

import torch


def sde_transition(actor, obs, x, index, noise_scale):
    """Euler-Maruyama conditional for x=(1-t)*noise+t*action, t increasing."""
    if noise_scale <= 0:
        raise ValueError("a positive SDE diffusion scale is required")
    dt = 1. / actor.steps
    t = index.to(x).reshape(-1, 1) * dt
    velocity = actor.velocity(obs, x, t)
    # score(x,t) = (t*v - x)/(1-t); choose sigma^2(t)=eta^2*(1-t).
    # The forward drift is v + sigma^2 * score / 2 in the noise-to-data clock.
    drift = velocity + .5 * noise_scale**2 * (t * velocity - x)
    mean = x + dt * drift
    std = noise_scale * torch.sqrt((1 - t) * dt)
    return mean, std


def log_probability(x, mean, std):
    return (-.5 * ((x - mean) / std).square() - std.log() - .5 * math.log(2 * math.pi)).sum(-1)


@torch.no_grad()
def draw_path(actor, obs, noise_scale, generator):
    """Keep unclipped latent transitions. Action clipping is part of the environment interface."""
    def noise():
        return torch.randn((len(obs), actor.actions), generator=generator, device=obs.device, dtype=obs.dtype)
    x = noise()
    path = []
    for i in range(actor.steps):
        index = torch.full((len(obs),), i, dtype=torch.long, device=obs.device)
        mean, std = sde_transition(actor, obs, x, index, noise_scale)
        nxt = mean + std * noise()
        path.append((obs, x, index, nxt, log_probability(nxt, mean, std)))
        x = nxt
    return x.clamp(-1, 1), path


def group_advantages(returns):
    if len(returns) < 2:
        raise ValueError("GRPO needs multiple returns from each initial state")
    rewards = torch.as_tensor(returns, dtype=torch.float64)
    std = rewards.std(unbiased=False)
    if std < 1e-6:
        return torch.zeros_like(rewards, dtype=torch.float32)
    return ((rewards - rewards.mean()) / std).float()


def grpo_loss(actor, reference, batch, noise_scale, clip, kl_weight):
    obs, x, index, nxt, old_logp, advantage = batch
    mean, std = sde_transition(actor, obs, x, index, noise_scale)
    log_ratio = log_probability(nxt, mean, std) - old_logp
    ratio = torch.exp(log_ratio)
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("nonfinite GRPO likelihood ratio")
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    with torch.no_grad():
        reference_mean, _ = sde_transition(reference, obs, x, index, noise_scale)
    kl = .5 * ((reference_mean - mean) / std).square().sum(-1)
    loss = -surrogate.mean() + kl_weight * kl.mean()
    return loss, {"reference_kl": kl.mean().item(),
                  "clip_fraction": ((ratio - 1).abs() > clip).float().mean().item()}
