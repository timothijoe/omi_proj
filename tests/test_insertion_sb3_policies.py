import gymnasium as gym
import numpy as np
import torch

from omi_hil_rl.training.insertion_sb3_policies import InsertionPPOPolicy, InsertionSACPolicy


def test_flow_center_preserves_physical_actions_and_both_optimizers_own_the_flow():
    states = gym.spaces.Box(-np.inf, np.inf, (27,), np.float32)
    actions = gym.spaces.Box(-1., 1., (6,), np.float32)
    ppo = InsertionPPOPolicy(states, actions, lambda _: 3e-5, net_arch=dict(pi=[], vf=[96, 96]), use_flow=True)
    sac = InsertionSACPolicy(states, actions, lambda _: 3e-5, net_arch=dict(pi=[], qf=[96, 96]), use_flow=True)
    sac.actor.mu.net.load_state_dict(ppo.action_net.net.state_dict())
    obs = torch.randn(9, 27)
    expected = ppo.action_net.net(obs[:, :21], obs[:, 21:])
    torch.testing.assert_close(ppo._predict(obs, deterministic=True), expected, atol=2e-6, rtol=0)
    torch.testing.assert_close(sac._predict(obs, deterministic=True), expected, atol=2e-6, rtol=0)
    for center, optimizer in [(ppo.action_net, ppo.optimizer), (sac.actor.mu, sac.actor.optimizer)]:
        parameters = {id(p) for group in optimizer.param_groups for p in group["params"]}
        assert all(id(p) in parameters for p in center.net.parameters())
    action, logp = sac.actor.action_log_prob(obs)
    assert torch.isfinite(logp).all() and action.abs().max() <= 1
    (-logp.mean() + action.square().mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in sac.actor.mu.net.parameters())
