"""Standard fixed-temperature SAC losses, small actor LR, diagnostics and stop gates."""
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update

class MonitoredSAC(SAC):
    def __init__(self,*args,actor_lr=1e-6,**kwargs):
        self.actor_lr=actor_lr;self.last_diagnostics={}
        super().__init__(*args,**kwargs)
    def train(self,gradient_steps,batch_size=128):
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.critic.optimizer])
        for group in self.actor.optimizer.param_groups:group['lr']=self.actor_lr
        for _ in range(gradient_steps):
            batch=self.replay_buffer.sample(batch_size,env=self._vec_normalize_env)
            alpha=self.ent_coef_tensor
            actions,log_prob=self.actor.action_log_prob(batch.observations)
            with torch.no_grad():
                next_actions,next_logprob=self.actor.action_log_prob(batch.next_observations)
                qnext=torch.cat(self.critic_target(batch.next_observations,next_actions),dim=1).min(dim=1,keepdim=True).values
                discounts=batch.discounts if batch.discounts is not None else self.gamma
                targets=batch.rewards+(1-batch.dones)*discounts*(qnext-alpha*next_logprob.reshape(-1,1))
            predictions=self.critic(batch.observations,batch.actions)
            maximum=max(float(targets.abs().max()),max(float(q.abs().max().detach()) for q in predictions))
            if not np.isfinite(maximum) or maximum>50:raise RuntimeError('SAC value/target diagnostic stop; no target clipping: '+str(maximum))
            critic_loss=.5*sum(F.mse_loss(q,targets) for q in predictions)
            self.critic.optimizer.zero_grad();critic_loss.backward();torch.nn.utils.clip_grad_norm_(self.critic.parameters(),.5);self.critic.optimizer.step()
            qpolicy=torch.cat(self.critic(batch.observations,actions),dim=1).min(dim=1,keepdim=True).values
            actor_loss=(alpha*log_prob.reshape(-1,1)-qpolicy).mean()
            self.actor.optimizer.zero_grad();actor_loss.backward();torch.nn.utils.clip_grad_norm_(self.actor.parameters(),.5);self.actor.optimizer.step()
            polyak_update(self.critic.parameters(),self.critic_target.parameters(),self.tau)
            self._n_updates+=1
            self.last_diagnostics=dict(updates=self._n_updates,q_abs_max=max(float(q.abs().max().detach()) for q in predictions),target_abs_max=float(targets.abs().max()),td_abs_mean=float(torch.stack([abs(q.detach()-targets).mean() for q in predictions]).mean()),critic_loss=float(critic_loss.detach()),actor_loss=float(actor_loss.detach()))
        for key,value in self.last_diagnostics.items():self.logger.record('train/'+key,value)
