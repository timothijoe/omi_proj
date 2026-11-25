"""SAC head updates from immutable image-encoder features.

Matches SAC.update with a fully frozen encoder and image augmentation disabled.
Callers must bind caches to the encoder hash and retain original RGB records.
This is an optimization of the existing update, not a new observation contract.
"""
import math
import torch
from torch.nn import functional as F


def sample_features(actor, features, deterministic=False):
    mean,log_std=actor.head(features).chunk(2,-1)
    distribution=torch.distributions.Normal(mean,log_std.clamp(math.log(1e-5),math.log(5.)).exp())
    raw=mean if deterministic else distribution.rsample()
    return raw.tanh(),(distribution.log_prob(raw)-2*(math.log(2)-raw-F.softplus(-2*raw))).sum(-1,keepdim=True)


def q_features(critic, features, action):
    x=torch.cat((features,action),-1)
    return torch.stack([head(x) for head in critic.heads],0)


def update_features(agent,batch,*,demonstration_batch=None):
    if (not agent.freeze_encoder or agent.image_augmentation or agent.train_tactile_encoder or agent.train_fusion_layer
            or any(p.requires_grad for p in agent.actor.encoder.parameters())):
        raise ValueError('cached SAC requires a completely frozen encoder and no image augmentation')
    if not getattr(agent,'_feature_encoders_verified',False):
        reference=agent.actor.encoder.state_dict()
        for encoder in [agent.target.encoder]+([agent.bc_reference.encoder] if agent.bc_reference is not None else []):
            if any(not torch.equal(value,encoder.state_dict()[key]) for key,value in reference.items()):
                raise ValueError('target/reference encoders must match the frozen feature source')
        agent._feature_encoders_verified=True
    x=batch.observations['features'].to(agent.device);nx=batch.next_observations['features'].to(agent.device)
    if x.ndim!=2 or x.shape[1]!=128 or nx.shape!=x.shape or not torch.isfinite(x).all() or not torch.isfinite(nx).all():
        raise ValueError('finite N x 128 frozen image features required')
    action=batch.actions.to(agent.device);rewards=batch.rewards.to(agent.device);dones=batch.dones.to(agent.device)
    actor_update=agent.updates+1>agent.critic_warmup_updates and (agent.updates+1)%agent.ratio==0
    if agent.bc_weight and actor_update and (demonstration_batch is None or agent.bc_reference is None):
        raise ValueError('protected update requires demonstrations and BC reference')
    with torch.no_grad():
        next_action,next_log_prob=sample_features(agent.actor,nx)
        bootstrap=q_features(agent.target,nx,next_action).min(0).values
        target=rewards+agent.gamma*(1-dones)*bootstrap
    predicted=q_features(agent.critic,x,action);loss=(predicted-target.unsqueeze(0)).square().mean()
    agent._optimize(agent.critic_optimizer,loss,agent.critic.parameters());agent.updates+=1
    metrics=dict(update=agent.updates,critic_loss=float(loss.detach()),alpha=float(F.softplus(agent.temperature_raw).detach()),
                 critic_warmup=agent.updates<=agent.critic_warmup_updates,feature_cache=True,
                 reward_mean=float(rewards.mean()),positive_reward_count=int((rewards>0).sum()),terminal_count=int((dones>0).sum()))
    if actor_update:
        flags=[p.requires_grad for p in agent.critic.parameters()];agent.critic.requires_grad_(False)
        try:
            sampled,log_prob=sample_features(agent.actor,x)
            actor_loss=(F.softplus(agent.temperature_raw).detach()*log_prob-q_features(agent.critic,x,sampled).mean(0)).mean()
            if agent.bc_weight:
                demo=demonstration_batch;features=demo.observations['features'].to(agent.device)
                prediction=sample_features(agent.actor,features,True)[0]
                if agent.bc_axis_weights is None:bc_loss=F.mse_loss(prediction,demo.actions.to(agent.device))
                else:bc_loss=((prediction-demo.actions.to(agent.device)).square()*torch.as_tensor(agent.bc_axis_weights,device=agent.device)).mean()
                actor_loss=actor_loss+agent.bc_weight*bc_loss;metrics['bc_loss']=float(bc_loss.detach())
            agent._optimize(agent.actor_optimizer,actor_loss,agent.actor.head.parameters())
        finally:
            for param,flag in zip(agent.critic.parameters(),flags):param.requires_grad_(flag)
        alpha_loss=F.softplus(agent.temperature_raw)*(-next_log_prob.mean()+3.)
        agent._optimize(agent.alpha_optimizer,alpha_loss,[agent.temperature_raw])
        metrics.update(actor_loss=float(actor_loss.detach()),alpha_loss=float(alpha_loss.detach()))
    with torch.no_grad():
        for target_param,param in zip(agent.target.parameters(),agent.critic.parameters()):target_param.lerp_(param,agent.tau)
        if agent.bc_reference is not None:
            drift=sample_features(agent.actor,x,True)[0]-sample_features(agent.bc_reference,x,True)[0]
            metrics.update(bc_reference_mse=float(drift.square().mean()),bc_reference_max_abs=float(drift.abs().max()))
    return metrics
