"""No-gripper multimodal Gaussian actor, twin critics and SAC updates."""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from omi_hil_rl.training.eef_bc_stack import CurrentStackPolicy

VERSION = "omi-hil-sac-shared-serl-v2"
LEGACY_VERSION = "omi-hil-sac-no-gripper-v1"


def serl_head(inputs, outputs):
    # Official MLP activate_final=False: LN/tanh only after the first Dense.
    head = nn.Sequential(nn.Linear(inputs, 256), nn.LayerNorm(256, eps=1e-6),
                         nn.Tanh(), nn.Linear(256, 256), nn.Linear(256, outputs))
    for layer in head:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return head


def augment_images(observation, padding=4):
    """Random crop with replicate padding; same shift for every history slot.

    Each sample/view has its own shift. Never modifies replay tensors.
    """
    result = dict(observation)
    for key in ('rgb', 'wrist_rgb'):
        value = observation[key]
        batch, slots, channels, height, width = value.shape
        padded = F.pad(value.reshape(batch, slots*channels, height, width).float(),
                       (padding, padding, padding, padding), mode='replicate')
        offsets = torch.randint(2*padding+1, (batch, 2), device=value.device)
        rows = offsets[:, 0, None, None] + torch.arange(height, device=value.device)[None, :, None]
        cols = offsets[:, 1, None, None] + torch.arange(width, device=value.device)[None, None, :]
        cropped = padded.permute(0, 2, 3, 1)[torch.arange(batch, device=value.device)[:, None, None], rows, cols]
        result[key] = cropped.permute(0, 3, 1, 2).reshape(value.shape).to(value.dtype)
    return result


class Encoder(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = deepcopy(recipe)
        if recipe["encoder"] == "synthetic-test":
            self.model = nn.Sequential(nn.Linear(14 + 10, 128), nn.ReLU())
        elif recipe["encoder"] == "current9stack":
            self.model = CurrentStackPolicy(recipe["base_contract"], joint_mode="off")
            self.model.head = nn.Sequential(self.model.head[0], nn.ReLU())
            norm = recipe["normalization"]
            for name, shape in (("tactile_mean", (1, 1, 10, 1, 1)), ("tactile_std", (1, 1, 10, 1, 1)),
                                ("state_mean", (1, 1, 14)), ("state_std", (1, 1, 14))):
                value = torch.as_tensor(norm[name], dtype=torch.float32).reshape(shape)
                if not torch.isfinite(value).all() or (name.endswith("std") and not (value > 0).all()):
                    raise ValueError("invalid normalization: " + name)
                self.register_buffer(name, value)
        else:
            raise ValueError("unsupported encoder")
        self.use_wrench = bool(recipe.get('wrench_history', False))
        if self.use_wrench:
            if recipe['encoder'] != 'current9stack':
                raise ValueError('wrench history requires the real current9stack encoder')
            for name in ('wrench_mean', 'wrench_std'):
                value = torch.as_tensor(recipe['normalization'][name], dtype=torch.float32).reshape(1, 1, 2, 6)
                if not torch.isfinite(value).all() or (name.endswith('std') and not (value > 0).all()):
                    raise ValueError('invalid normalization: ' + name)
                self.register_buffer(name, value)
            # Chronological dual-finger six-vectors (120) + per-finger validity (20).
            self.wrench_encoder = nn.Sequential(nn.Linear(140, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.wrench_fusion = nn.Sequential(nn.Linear(128 + 64, 128), nn.ReLU())
        self.eval()  # disable wrist dropout; trainable parameters still receive gradients

    def initialize_pretrained(self, weights):
        if self.recipe["encoder"] == "current9stack":
            self.model.initialize_pretrained(weights)

    def forward(self, obs):
        if self.recipe["encoder"] == "synthetic-test":
            state = obs["state"][:, -1].float().clone()
            state[:, :7] = 0
            return self.model(torch.cat((state, obs["tactile"][:, -1].float().mean((2, 3))), -1))
        x = (obs["rgb"].float() / 255.,
             (obs["tactile"].float() - self.tactile_mean) / self.tactile_std,
             (obs["state"].float() - self.state_mean) / self.state_std,
             obs["wrist_rgb"].float() / 255., obs["camera_mask"].float())
        features = self.model.forward_windows(x, obs["history_mask"].bool())
        if self.use_wrench:
            wrench = obs['wrench'].float()
            mask = obs['wrench_mask'].bool() & obs['history_mask'].bool()[:, :, None]
            if wrench.shape[1:] != (10, 2, 6) or mask.shape != wrench.shape[:-1]:
                raise ValueError('expected dual-finger ten-slot wrench history')
            normalized = torch.where(mask[..., None], (wrench - self.wrench_mean) / self.wrench_std, 0.)
            wrench_features = self.wrench_encoder(torch.cat((normalized.flatten(1), mask.float().flatten(1)), -1))
            features = self.wrench_fusion(torch.cat((features, wrench_features), -1))
        return features


class Actor(nn.Module):
    def __init__(self, recipe, encoder=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else Encoder(recipe)
        self.head = serl_head(128, 12)
        # Equivalent to separate six-output mean/std Dense layers.
        nn.init.xavier_uniform_(self.head[-1].weight[:6])
        nn.init.xavier_uniform_(self.head[-1].weight[6:])

    def sample(self, observation, deterministic=False, *, detach_encoder=False):
        features = self.encoder(observation)
        if detach_encoder:
            features = features.detach()
        mean, log_std = self.head(features).chunk(2, -1)
        log_std = log_std.clamp(math.log(1e-5), math.log(5.))
        distribution = torch.distributions.Normal(mean, log_std.exp())
        raw = mean if deterministic else distribution.rsample()
        action = raw.tanh()
        # Stable tanh-Jacobian correction, including saturated actions.
        log_prob = (distribution.log_prob(raw) - 2 * (math.log(2) - raw - F.softplus(-2 * raw))).sum(-1, keepdim=True)
        return action, log_prob


class Critics(nn.Module):
    def __init__(self, recipe, encoder=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else Encoder(recipe)
        self.heads = nn.ModuleList([serl_head(134, 1) for _ in range(2)])

    def forward(self, observation, action):
        x = torch.cat((self.encoder(observation), action), -1)
        return torch.stack([head(x) for head in self.heads], 0)


class LegacyActor(Actor):
    """Keep existing BC training and v1 actor inference architecture unchanged."""
    def __init__(self, recipe):
        nn.Module.__init__(self)
        self.encoder = Encoder(recipe)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 12))

    def sample(self, observation, deterministic=False):
        mean, log_std = self.head(self.encoder(observation)).chunk(2, -1)
        distribution = torch.distributions.Normal(mean, log_std.clamp(-5., 2.).exp())
        raw = mean if deterministic else distribution.rsample()
        log_prob = (distribution.log_prob(raw) - 2*(math.log(2)-raw-F.softplus(-2*raw))).sum(-1, keepdim=True)
        return raw.tanh(), log_prob


class SAC:
    """RLPD-style backup: min target Q, no entropy in backup; mean Q actor loss.

    Timeout dones are masked by the replay sampler; successes disable bootstrap.
    The caller controls critic/actor update ratio, by default two to one.
    """
    model_version = VERSION

    def create_encoder(self, recipe):
        return Encoder(recipe)

    def trainable_encoder_modules(self):
        modules = []
        if self.train_tactile_encoder: modules.append(self.actor.encoder.model.touch)
        if self.train_fusion_layer: modules.append(self.actor.encoder.model.head)
        return modules

    def __init__(self, recipe, contract, *, device="cpu", learning_rate=3e-4,
                 gamma=.98, tau=.005, critic_actor_ratio=2, pretrained=None, image_augmentation=True,
                 freeze_encoder=False, critic_warmup_updates=0, bc_weight=0., actor_learning_rate=None,
                 train_tactile_encoder=False, train_fusion_layer=False, encoder_learning_rate=1e-5,
                 bc_axis_weights=None, bc_anchor_weight=0.):
        if recipe["encoder"] == "synthetic-test" and contract["config"]["transport"] != "fake":
            raise ValueError("synthetic encoder is forbidden for real observations")
        if not 0 <= gamma <= 1 or not 0 < tau <= 1 or critic_actor_ratio < 1:
            raise ValueError("invalid SAC hyperparameters")
        if recipe["encoder"] == "current9stack":
            from omi_hil_rl.training.eef_bc_grid import GridProfile
            if recipe["base_contract"] != GridProfile(contract["config"]["wrist_camera"]).CONTRACT:
                raise ValueError("encoder and transport base observation contracts disagree")
            if contract["config"]["transport"] == "ros" and recipe.get("sdk_convention") != contract["config"]["sdk_convention"]:
                raise ValueError("recipe and transport SDK conversions disagree")
        self.recipe, self.contract = deepcopy(recipe), deepcopy(contract)
        self.device = torch.device(device)
        if critic_warmup_updates < 0 or not math.isfinite(bc_weight) or bc_weight < 0:
            raise ValueError('invalid BC protection settings')
        if not math.isfinite(bc_anchor_weight) or bc_anchor_weight<0:
            raise ValueError('invalid BC anchor weight')
        self.bc_anchor_weight=float(bc_anchor_weight)
        if critic_warmup_updates and not freeze_encoder:
            raise ValueError('critic warmup requires a frozen shared encoder')
        if (train_tactile_encoder or train_fusion_layer) and (not freeze_encoder or recipe['encoder'] != 'current9stack'):
            raise ValueError('selective tactile/fusion training requires frozen current9stack encoder')
        if not math.isfinite(encoder_learning_rate) or encoder_learning_rate <= 0:
            raise ValueError('invalid encoder learning rate')
        self.freeze_encoder = freeze_encoder
        self.train_tactile_encoder = train_tactile_encoder
        self.train_fusion_layer = train_fusion_layer
        self.encoder_learning_rate = encoder_learning_rate
        self.critic_warmup_updates, self.bc_weight = critic_warmup_updates, bc_weight
        if bc_axis_weights is not None:
            weights=np.asarray(bc_axis_weights,dtype=float)
            if weights.shape!=(6,) or not np.isfinite(weights).all() or np.any(weights<=0):
                raise ValueError('six finite positive imitation axis weights required')
            self.bc_axis_weights=weights.tolist()
        else:self.bc_axis_weights=None
        self.actor_learning_rate = learning_rate if actor_learning_rate is None else actor_learning_rate
        if not math.isfinite(self.actor_learning_rate) or self.actor_learning_rate <= 0:
            raise ValueError('invalid actor learning rate')
        self.bc_reference = None
        self.bc_provenance = None
        encoder = self.create_encoder(recipe)
        self.actor, self.critic = Actor(recipe, encoder), Critics(recipe, encoder)
        if pretrained is not None:
            encoder.initialize_pretrained(pretrained)
        if freeze_encoder:
            encoder.requires_grad_(False)
        # Include tactile weights in the optimizer from construction, even while
        # warmup suppresses their gradients; this keeps restore param groups stable.
        encoder_modules = self.trainable_encoder_modules()
        for module in encoder_modules:
            module.requires_grad_(True)
        self.actor.to(self.device).eval()
        self.critic.to(self.device).eval()
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.temperature_raw = nn.Parameter(torch.tensor(math.log(math.expm1(.01)), device=self.device))
        # Only the critic optimizer owns the shared fused encoder. The actor
        # detaches it; our fused proprio adapter differs from the reference's
        # separately trainable proprio branch. Standalone BC can still train it.
        self.actor_optimizer = torch.optim.Adam(self.actor.head.parameters(), lr=self.actor_learning_rate)
        if encoder_modules:
            self.critic_optimizer = torch.optim.Adam([
                dict(params=list(self.critic.heads.parameters()), lr=learning_rate),
                dict(params=[p for p in encoder.parameters() if p.requires_grad], lr=encoder_learning_rate)])
        else:
            self.critic_optimizer = torch.optim.Adam([p for p in self.critic.parameters() if p.requires_grad], lr=learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.temperature_raw], lr=learning_rate)
        self.gamma, self.tau, self.ratio = gamma, tau, critic_actor_ratio
        self.image_augmentation = image_augmentation
        self.learning_rate, self.updates = learning_rate, 0
        self._configure_encoder_gradients()

    def _configure_encoder_gradients(self):
        for module in self.trainable_encoder_modules():
            module.requires_grad_(self.updates >= self.critic_warmup_updates)

    def observation(self, obs, *, single=False):
        return {key: torch.as_tensor(value, device=self.device).unsqueeze(0) if single
                else torch.as_tensor(value, device=self.device) for key, value in obs.items()}

    @torch.inference_mode()
    def act(self, obs, deterministic=False):
        return self.actor.sample(self.observation(obs, single=True), deterministic)[0][0].cpu().numpy()

    @staticmethod
    def _optimize(optimizer, loss, parameters):
        if not torch.isfinite(loss):
            raise ValueError("nonfinite SAC loss")
        parameters = [p for p in parameters if p.requires_grad]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
        optimizer.step()

    def initialize_bc(self, state, *, provenance=None):
        """Fresh SAC only: copy the entire BC actor and synchronize target encoder."""
        if self.updates or self.actor_optimizer.state or self.critic_optimizer.state:
            raise ValueError('BC initialization requires a fresh learner')
        if state['version'] != self.model_version or state['contract'] != self.contract or state['recipe'] != self.recipe:
            raise ValueError('BC architecture/contract/recipe mismatch')
        self.actor.load_state_dict(state['actor'], strict=True)
        self.target.load_state_dict(self.critic.state_dict(), strict=True)
        self.bc_reference = deepcopy(self.actor).requires_grad_(False).eval()
        self.bc_provenance = deepcopy(provenance)

    def update(self, batch, human_batch=None, *, demonstration_batch=None):
        # Keep the historical human_batch call compatible; simulated teachers
        # use the neutral alias without changing their stored provenance.
        if demonstration_batch is not None:
            if human_batch is not None:
                raise ValueError('provide one demonstration batch')
            human_batch = demonstration_batch
        actor_update = self.updates + 1 > self.critic_warmup_updates and (self.updates + 1) % self.ratio == 0
        if self.bc_weight and actor_update and (human_batch is None or self.bc_reference is None):
            raise ValueError('protected actor update requires human batch and frozen BC reference')
        if self.bc_anchor_weight and actor_update and self.bc_reference is None:
            raise ValueError('BC anchoring requires frozen BC reference')
        self._configure_encoder_gradients()
        tactile_trainable = bool(self.train_tactile_encoder and self.updates >= self.critic_warmup_updates)
        obs, nxt = self.observation(batch.observations), self.observation(batch.next_observations)
        if self.image_augmentation and self.recipe['encoder'] == 'current9stack':
            obs, nxt = augment_images(obs), augment_images(nxt)
        action = batch.actions.to(self.device)
        rewards, dones = batch.rewards.to(self.device), batch.dones.to(self.device)
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(nxt)
            bootstrap_q = self.target(nxt, next_action).min(0).values
            target = rewards + self.gamma * (1 - dones) * bootstrap_q
        predicted_q = self.critic(obs, action)
        td_error = predicted_q - target.unsqueeze(0)
        critic_loss = td_error.square().mean()
        self._optimize(self.critic_optimizer, critic_loss, self.critic.parameters())
        self.updates += 1
        metrics = dict(update=self.updates, critic_loss=float(critic_loss.detach()), alpha=float(F.softplus(self.temperature_raw).detach()))
        # Pre-optimizer values from this actual Critic batch, not extra sampled
        # probes. Dones already exclude time-limit truncation in replay.
        with torch.no_grad():
            positive, terminal = rewards > 0, dones > 0
            q = predicted_q.detach().mean(0)
            metrics.update(
                batch_samples=rewards.numel(),
                positive_reward_count=int(positive.sum()),
                terminal_count=int(terminal.sum()),
                positive_terminal_count=int((positive & terminal).sum()),
                reward_mean=float(rewards.mean()),
                q_mean=float(q.mean()), q_min=float(q.min()), q_max=float(q.max()),
                target_q_mean=float(target.mean()), target_q_min=float(target.min()),
                target_q_max=float(target.max()), target_q_negative_count=int((target < 0).sum()),
                bootstrap_q_mean=float(bootstrap_q.mean()),
                td_abs_mean=float(td_error.detach().abs().mean()))
            if positive.any():
                metrics['positive_q_mean'] = float(q[positive].mean())
            if terminal.any():
                metrics['terminal_target_mean'] = float(target[terminal].mean())
        metrics['critic_warmup'] = self.updates <= self.critic_warmup_updates
        metrics['tactile_encoder_trainable'] = tactile_trainable
        metrics['fusion_layer_trainable'] = bool(self.train_fusion_layer and not metrics['critic_warmup'])
        if actor_update:
            # Freeze critic parameters while retaining dQ/da for the actor.
            flags = [p.requires_grad for p in self.critic.parameters()]
            self.critic.requires_grad_(False)
            try:
                sampled, log_prob = self.actor.sample(obs, detach_encoder=True)
                actor_loss = (F.softplus(self.temperature_raw).detach() * log_prob - self.critic(obs, sampled).mean(0)).mean()
                if self.bc_weight:
                    human_obs = self.observation(human_batch.observations)
                    human_prediction = self.actor.sample(human_obs, True, detach_encoder=True)[0]
                    if self.bc_axis_weights is None:
                        bc_loss = F.mse_loss(human_prediction, human_batch.actions.to(self.device))
                    else:
                        squared=(human_prediction-human_batch.actions.to(self.device)).square()
                        bc_loss=(squared*torch.tensor(self.bc_axis_weights,device=self.device,dtype=squared.dtype)).mean()
                    actor_loss = actor_loss + self.bc_weight * bc_loss
                    metrics['bc_loss'] = float(bc_loss.detach())
                if self.bc_anchor_weight:
                    with torch.no_grad():reference=self.bc_reference.sample(obs,True)[0]
                    anchored=self.actor.sample(obs,True,detach_encoder=True)[0]
                    anchor_loss=F.mse_loss(anchored,reference)
                    actor_loss=actor_loss+self.bc_anchor_weight*anchor_loss
                    metrics['bc_anchor_loss']=float(anchor_loss.detach())
                self._optimize(self.actor_optimizer, actor_loss, self.actor.head.parameters())
            finally:
                for parameter, flag in zip(self.critic.parameters(), flags):
                    parameter.requires_grad_(flag)
            alpha_loss = F.softplus(self.temperature_raw) * (-next_log_prob.mean() + 3.)  # target entropy=-6/2
            self._optimize(self.alpha_optimizer, alpha_loss, [self.temperature_raw])
            metrics.update(actor_loss=float(actor_loss.detach()), alpha_loss=float(alpha_loss.detach()))
        with torch.no_grad():
            for target_param, param in zip(self.target.parameters(), self.critic.parameters()):
                target_param.lerp_(param, self.tau)
            if self.bc_reference is not None:
                drift = self.actor.sample(obs, True)[0] - self.bc_reference.sample(obs, True)[0]
                metrics.update(bc_reference_mse=float(drift.square().mean()),
                               bc_reference_max_abs=float(drift.abs().max()))
        return metrics

    def checkpoint(self):
        state=dict(version=self.model_version, recipe=self.recipe, contract=self.contract, updates=self.updates,
            hyperparameters=dict(learning_rate=self.learning_rate, gamma=self.gamma, tau=self.tau, critic_actor_ratio=self.ratio,
                                 image_augmentation=self.image_augmentation, freeze_encoder=self.freeze_encoder,
                                 critic_warmup_updates=self.critic_warmup_updates, bc_weight=self.bc_weight,
                                 actor_learning_rate=self.actor_learning_rate,
                                 train_tactile_encoder=self.train_tactile_encoder,
                                 train_fusion_layer=self.train_fusion_layer,
                                 encoder_learning_rate=self.encoder_learning_rate,bc_axis_weights=self.bc_axis_weights),
            bc_reference=None if self.bc_reference is None else self.bc_reference.state_dict(),
            bc_provenance=self.bc_provenance,
            actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(),
            temperature_raw=self.temperature_raw.detach(), actor_optimizer=self.actor_optimizer.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(), alpha_optimizer=self.alpha_optimizer.state_dict(),
            torch_rng=torch.get_rng_state(),
            numpy_rng=[np.random.get_state()[0], np.random.get_state()[1].tolist(),
                       *np.random.get_state()[2:]],
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [])
        if self.bc_anchor_weight:
            state['hyperparameters']['bc_anchor_weight']=self.bc_anchor_weight
        return state

    @classmethod
    def restore(cls, state, *, device="cpu", expected_contract=None):
        if state["version"] != cls.model_version or (expected_contract is not None and state["contract"] != expected_contract):
            raise ValueError("SAC checkpoint/contract mismatch; v1 requires a new v2 run, not --resume")
        for key, value in state['actor'].items():
            if key.startswith('encoder.') and not torch.equal(value, state['critic'][key]):
                raise ValueError('checkpoint shared encoder copies disagree')
        agent = cls(state["recipe"], state["contract"], device=device, **state["hyperparameters"])
        for name in ("actor", "critic", "target"):
            getattr(agent, name).load_state_dict(state[name], strict=True)
        if state.get('bc_reference') is not None:
            agent.bc_reference = deepcopy(agent.actor).requires_grad_(False).eval()
            agent.bc_reference.load_state_dict(state['bc_reference'], strict=True)
        agent.bc_provenance = state.get('bc_provenance')
        with torch.no_grad():
            agent.temperature_raw.copy_(state["temperature_raw"])
        for name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
            getattr(agent, name).load_state_dict(state[name])
        agent.updates = state["updates"]
        agent._configure_encoder_gradients()
        torch.set_rng_state(state["torch_rng"].cpu())
        rng = state["numpy_rng"]
        np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:]))
        if agent.device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
        return agent


def load_actor(path, contract, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    if state["version"] not in (VERSION, LEGACY_VERSION) or state["contract"] != contract:
        raise ValueError("actor checkpoint/observation/action contract mismatch")
    if state["recipe"]["encoder"] == "synthetic-test" and contract["config"]["transport"] != "fake":
        raise ValueError("synthetic encoder cannot control real hardware")
    actor_class = Actor if state['version'] == VERSION else LegacyActor
    actor = actor_class(state["recipe"]).to(device).eval()
    actor.load_state_dict(state["actor"], strict=True)
    return actor, state["updates"], state["recipe"]
