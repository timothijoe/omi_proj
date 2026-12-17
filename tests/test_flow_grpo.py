import torch

from omi_hil_rl.training.flow_matching import ActionFlow
from omi_hil_rl.training.flow_grpo import draw_path, group_advantages, grpo_loss, log_probability, sde_transition


def test_on_policy_transition_ratios_and_advantage_gradient():
    torch.manual_seed(17)
    actor = ActionFlow(4, 3)
    ref = ActionFlow(4, 3)
    ref.load_state_dict(actor.state_dict())
    obs = torch.randn(8, 4)
    _, path = draw_path(actor, obs, .35, torch.Generator().manual_seed(3))
    data = tuple(torch.cat(col) for col in zip(*path))
    states, latent, index, nxt, old_logp = data
    mean, std = sde_transition(actor, states, latent, index, .35)
    torch.testing.assert_close(log_probability(nxt, mean, std), old_logp, atol=1e-5, rtol=1e-5)
    rewards = group_advantages([2., 0., 1., 0., 3., 1., 0., 1.])
    loss, metrics = grpo_loss(actor, ref, (*data, rewards.repeat(actor.steps)), .35, .15, .03)
    loss.backward()
    assert metrics["clip_fraction"] == 0 and metrics["reference_kl"] < 1e-10
    assert sum(p.grad.abs().sum() for p in actor.parameters()) > 0
    assert not group_advantages([3., 3., 3., 3.]).any()


def test_zero_diffusion_limit_and_finite_matching_update():
    torch.manual_seed(4)
    actor = ActionFlow(4, 3)
    obs, x = torch.randn(8, 4), torch.randn(8, 3)
    expected = actor(obs, x)
    for i in range(actor.steps):
        x, _ = sde_transition(actor, obs, x, torch.full((8,), i), 1e-7)
    torch.testing.assert_close(x.clamp(-1, 1), expected)
    loss = actor.matching_loss(obs, torch.zeros_like(x))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in actor.parameters())
