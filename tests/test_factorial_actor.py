import torch
from omi_hil_rl.training.factorial_actor import WaypointGaussian, OnPolicyUpdate, SoftUpdate
from omi_hil_rl.training.flow_matching import network, ActionFlow


def test_widened_center_reproduces_both_il_policies_at_any_sensor_value():
    torch.manual_seed(72)
    s, hint, z = torch.randn(9,21), torch.randn(9,1), torch.randn(9,30)
    for use_flow in (False,True):
        old = ActionFlow(21,30) if use_flow else network(21,30)
        actor = WaypointGaussian(use_flow, [.045,.014,.065,.012,.012,.012])
        actor.initialize(old)
        expanded = torch.cat((s,hint,z),1) if use_flow else torch.cat((s,hint),1)
        expected = old(s,z) if use_flow else old(s).tanh()
        torch.testing.assert_close(actor.normal(expanded).mean.tanh(), expected, rtol=0,atol=2e-6)


def test_zero_group_signal_and_all_three_real_updates():
    torch.manual_seed(17)
    cfg=dict(lr=.0001,critic_lr=.0003,gamma=.98,gae_lambda=.95,clip=.2,ppo_epochs=2,grpo_epochs=2,
             batch=4,sac_updates_per_round=2,sac_tau=.01,sac_initial_entropy_coefficient=.001)
    for name in ("ppo","grpo","sac"):
        actor=WaypointGaussian(False,[.04]*6)
        s=torch.randn(8,22)
        with torch.no_grad():
            dist=actor.normal(s)
            raw=dist.sample()
            lp=dist.log_prob(raw).sum(1,keepdim=True)
        d=dict(obs=s, next_obs=torch.randn_like(s), reward=torch.zeros(8,1), raw=raw,
               logp=lp, done=torch.tensor([0.,1.]*4)[:,None],action=raw.tanh())
        learner=SoftUpdate(actor,cfg) if name=="sac" else OnPolicyUpdate(actor,cfg,name=="grpo")
        before=[p.detach().clone() for p in actor.center.parameters()]
        if name=="grpo":
            assert learner.update(d,2,4)["updates"]==0
        d["reward"][1]=1.
        assert learner.update(d,2,4)["updates"]>0
        assert any(not torch.equal(old,p) for old,p in zip(before,actor.center.parameters()))
