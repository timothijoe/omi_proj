"""Rule intervention replay/learning for the independent hierarchy.

Privileged rule decisions remain outside the actor observation. Scripted
corrections are never relabeled as human data or autonomous success.
"""
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3.common.buffers import DictReplayBuffer

from ..executed_action_sac import ExecutedActionSAC

INTERVENTION_VERSION = 'hierarchical-scripted-takeover-v1'


class StdCappedLinear(torch.nn.Linear):
    def forward(self,inputs):
        return torch.clamp(super().forward(inputs),max=self.max_log_std)


class ScriptedReplayBuffer(DictReplayBuffer):
    def __init__(self, *args, intervention_fraction=.5, **kwargs):
        super().__init__(*args, **kwargs)
        if self.n_envs != 1:
            raise ValueError('scripted hierarchy replay currently supports one environment')
        if not np.isfinite(intervention_fraction) or not 0 <= intervention_fraction <= 1:
            raise ValueError('intervention_fraction must be in [0, 1]')
        self.intervention_fraction = float(intervention_fraction)
        self.scripted = np.zeros((self.buffer_size, self.n_envs), bool)
        self.proposed_actions = np.zeros_like(self.actions)
        self.episode_seeds = np.full((self.buffer_size, self.n_envs), -1, np.int64)
        self.episode_steps = np.zeros((self.buffer_size, self.n_envs), np.int64)

    def add(self, obs, next_obs, action, reward, done, infos):
        if len(infos) != self.n_envs:
            raise ValueError('one provenance record per transition required')
        for i, info in enumerate(infos):
            source = info.get('action_source')
            if source not in ('policy', 'scripted_intervention'):
                raise ValueError('invalid action provenance for online scripted training')
            executed = np.asarray(info['executed_action'], np.float32)
            proposed = np.asarray(info['policy_action'], np.float32)
            if (executed.shape != (self.action_dim,) or proposed.shape != (self.action_dim,)
                    or not np.isfinite(proposed).all() or not np.isfinite(executed).all()
                    or np.any(np.abs(proposed) > 1) or np.any(np.abs(executed) > 1)):
                raise ValueError('invalid proposed/executed action')
            if not np.array_equal(np.asarray(action).reshape(self.n_envs, self.action_dim)[i], executed):
                raise ValueError('replay must receive the executed action, not the proposal')
            if source == 'policy' and not np.array_equal(proposed, executed):
                raise ValueError('policy source cannot hide an action replacement')
            self.scripted[self.pos, i] = source == 'scripted_intervention'
            self.proposed_actions[self.pos, i] = proposed
            self.episode_seeds[self.pos, i] = info['episode_seed']
            self.episode_steps[self.pos, i] = info['episode_step']
        super().add(obs, next_obs, action, reward, done, infos)

    def counts(self):
        scripted = int(self.scripted[:self.size()].sum())
        return dict(total=self.size(), scripted_intervention=scripted,
                    policy=self.size()-scripted, human=0)

    def sample(self, batch_size, env=None):
        if not self.size():
            raise RuntimeError('empty replay')
        rules = np.flatnonzero(self.scripted[:self.size(), 0])
        n = int(round(batch_size*self.intervention_fraction)) if len(rules) else 0
        chosen = np.concatenate([np.random.choice(rules, n, replace=True) if n else np.empty(0, int),
                                 np.random.randint(0, self.size(), batch_size-n)])
        np.random.shuffle(chosen)
        return self._get_samples(chosen, env=env)

    def sample_scripted(self, batch_size, env=None):
        rules = np.flatnonzero(self.scripted[:self.size(), 0])
        if not len(rules):
            return None
        return self._get_samples(np.random.choice(rules, batch_size, replace=True), env=env)


class ScriptedInterventionSAC(ExecutedActionSAC):
    """Off-policy SAC plus optional actor correction from actual rule transitions."""
    def __init__(self, *args, intervention_bc_weight=1., initial_policy_std=None,
                 max_policy_std=None, actor_learning_rate=None, **kwargs):
        if not np.isfinite(intervention_bc_weight) or intervention_bc_weight < 0:
            raise ValueError('nonnegative intervention BC weight required')
        if initial_policy_std is not None and (not np.isfinite(initial_policy_std) or not 0<initial_policy_std<=1):
            raise ValueError('initial_policy_std must be in (0, 1]')
        self.initial_policy_std=initial_policy_std
        if max_policy_std is not None and (not np.isfinite(max_policy_std) or not 0<max_policy_std<=1):
            raise ValueError('max_policy_std must be in (0,1]')
        if actor_learning_rate is not None and (not np.isfinite(actor_learning_rate) or actor_learning_rate<=0):
            raise ValueError('positive actor learning rate required')
        if initial_policy_std is not None and max_policy_std is not None and initial_policy_std>max_policy_std:
            raise ValueError('initial std cannot exceed the configured maximum')
        self.max_policy_std=max_policy_std;self.actor_learning_rate=actor_learning_rate
        super().__init__(*args, **kwargs)
        self.intervention_bc_weight = float(intervention_bc_weight)
        self.intervention_bc_updates = 0

    def _setup_model(self):
        super()._setup_model()
        if self.max_policy_std is not None:
            if self.use_sde:raise ValueError('std cap requires ordinary Gaussian SAC')
            old=self.actor.log_std
            bounded=StdCappedLinear(old.in_features,old.out_features,device=old.weight.device,dtype=old.weight.dtype)
            # Reuse Parameter objects, preserving the optimizer's references and
            # the existing state-dict keys. No action clipping is introduced.
            bounded.weight=old.weight;bounded.bias=old.bias;bounded.max_log_std=float(np.log(self.max_policy_std))
            self.actor.log_std=bounded
        if self.initial_policy_std is not None:
            if self.use_sde:raise ValueError('explicit initial std currently requires ordinary Gaussian SAC')
            # Load restores saved actor weights after _setup_model; this only
            # defines fresh initialization, never reinitializes a resumed actor.
            with torch.no_grad():
                self.actor.log_std.weight.zero_()
                self.actor.log_std.bias.fill_(float(np.log(self.initial_policy_std)))

    def _update_learning_rate(self,optimizers):
        super()._update_learning_rate(optimizers)
        values=optimizers if isinstance(optimizers,list) else [optimizers]
        if self.actor_learning_rate is not None and self.actor.optimizer in values:
            for group in self.actor.optimizer.param_groups:group['lr']=self.actor_learning_rate
            self.logger.record('train/actor_learning_rate',self.actor_learning_rate)

    def train(self, gradient_steps, batch_size=64):
        super().train(gradient_steps, batch_size)
        if not self.intervention_bc_weight:
            return
        if not isinstance(self.replay_buffer, ScriptedReplayBuffer):
            raise ValueError('scripted SAC requires provenance-aware replay')
        batch = self.replay_buffer.sample_scripted(batch_size, env=self._vec_normalize_env)
        if batch is None:
            return
        predicted = self.actor(batch.observations, deterministic=True)
        loss = self.intervention_bc_weight*F.mse_loss(predicted, batch.actions)
        self.actor.optimizer.zero_grad()
        loss.backward()
        self.actor.optimizer.step()
        self.intervention_bc_updates += 1
        self.logger.record('train/scripted_correction_loss', float(loss.detach()))
