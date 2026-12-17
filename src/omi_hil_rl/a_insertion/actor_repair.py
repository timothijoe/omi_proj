"""Explicit offline correction of an existing actor, with paired checkpoint export.

No ROS, SDK or motion interfaces. Encoder, critics, targets, temperature and SAC
counters are immutable during repair. Exported candidates cannot execute.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def stereo_shift(rgb, offsets, pad=4):
    """Translate each wrist image and stereo pair, retaining relative disparity.

    offsets is [batch,2,2], indexing wrist then shared head (y,x) in [0,2*pad].
    Values, camera order, image size and action coordinates are unchanged.
    """
    if rgb.ndim != 5 or rgb.shape[1:3] != (3, 3):
        raise ValueError('expected [batch,3 cameras,3 channels,H,W]')
    if type(pad) is not int or pad < 0:
        raise ValueError('nonnegative integer padding required')
    offsets = torch.as_tensor(offsets)
    if offsets.shape != (len(rgb), 2, 2) or offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError('integer wrist/stereo offsets required')
    if bool(((offsets < 0) | (offsets > 2 * pad)).any()):
        raise ValueError('shift exceeds padding')
    h, w = rgb.shape[-2:]
    padded = F.pad(rgb.flatten(0, 1), (pad, pad, pad, pad), mode='replicate')
    result = []
    for i, pair in enumerate(offsets.cpu().tolist()):
        for camera, (y, x) in enumerate([pair[0], pair[1], pair[1]]):
            result.append(padded[i * 3 + camera, :, y:y+h, x:x+w])
    return torch.stack(result).reshape_as(rgb)


class ActorRepair:
    """A separate supervised optimizer; never call Learner.bc_step on SAC repair.

    bc_step would reset target networks, which must remain intact for SAC
    continuation. Stale actor momentum is explicitly cleared on export, while
    all critic/encoder optimizer state is retained.
    """
    fixed_modules = ('encoder', 'critics', 'target_encoder', 'target_critics')

    def __init__(self, learner, *, learning_rate=3e-5, provenance):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('positive finite learning rate required')
        if learner.updates < 1:
            raise ValueError('actor repair requires an existing trained SAC learner')
        if learner.execution_restriction not in (None, 'offline_actor_repair'):
            raise ValueError('unknown checkpoint restriction')
        self.learner = learner
        self.optimizer = torch.optim.Adam(learner.actor.parameters(), lr=learning_rate)
        protected=list(self.fixed_modules)
        if learner.reference_encoder is not None:protected+=['reference_encoder','reference_actor']
        self.fixed = {n: state_digest(getattr(learner, n).state_dict()) for n in protected}
        self.encoder_digest = self.fixed['encoder']
        self.alpha = learner.log_alpha.detach().clone()
        self.counts = (learner.updates, learner.actor_updates, learner.bc_updates)
        self.base_offline_updates = learner.offline_actor_updates
        self.steps = 0
        self.finalized = False
        learner.execution_restriction = 'offline_actor_repair'
        learner.candidate_metadata = dict(
            method='supervised_actor_only_v1', learning_rate=learning_rate,
            provenance=copy.deepcopy(provenance), source_sac_updates=learner.updates,
            source_actor_updates=learner.actor_updates, source_bc_updates=learner.bc_updates,
            prior_candidate=copy.deepcopy(learner.candidate_metadata),
            inference_only_until_separate_field_qualification=True)
        prior=learner.candidate_metadata['prior_candidate']
        if prior and learner.cfg.policy_reference_coefficient:
            learner.candidate_metadata['policy_reference']=copy.deepcopy(prior['policy_reference'])

    @torch.no_grad()
    def encode(self, observations):
        self.learner.encoder.eval()
        return self.learner.encoder(observations).detach()

    def step(self, batch):
        batch = self.learner.batch(batch)
        return self.step_encoded(self.encode(batch['obs']), batch['action'], batch['human'],
                                 encoder_digest=self.encoder_digest)

    def step_encoded(self, features, action, human, *, encoder_digest):
        if self.finalized:
            raise ValueError('repair already finalized')
        if encoder_digest != self.encoder_digest:
            raise ValueError('features belong to a different encoder')
        if features.ndim != 2 or features.shape[1] != self.learner.cfg.feature_dim:
            raise ValueError('invalid feature shape')
        if action.shape != (len(features), 6) or human.numel() != len(features) or human.dtype != torch.bool:
            raise ValueError('invalid action/human labels')
        use = human.reshape(-1)
        if not bool(use.any()):
            raise ValueError('repair requires actual human actions')
        if not torch.isfinite(features).all() or not torch.isfinite(action[use]).all() or bool((action[use].abs() > 1+1e-6).any()):
            raise ValueError('nonfinite/out-of-bounds repair data')
        self.learner.actor.train()
        predicted, _ = self.learner.actor(features.detach()[use], deterministic=True)
        loss = F.mse_loss(predicted, action[use].float())
        if not torch.isfinite(loss):
            raise ValueError('nonfinite actor repair loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.learner.actor.parameters(), 10., error_if_nonfinite=True)
        self.optimizer.step()
        self.steps += 1
        self.learner.offline_actor_updates = self.base_offline_updates + self.steps
        return dict(actor_repair_loss=float(loss.detach()), offline_actor_updates=self.learner.offline_actor_updates,
                    human_samples=int(use.sum()))

    def verify_and_finalize(self):
        for name in self.fixed:
            if state_digest(getattr(self.learner, name).state_dict()) != self.fixed[name]:
                raise ValueError('repair changed protected module: '+name)
        if not torch.equal(self.alpha, self.learner.log_alpha.detach()):
            raise ValueError('repair changed entropy temperature')
        if self.counts != (self.learner.updates, self.learner.actor_updates, self.learner.bc_updates):
            raise ValueError('repair changed SAC/BC counters')
        if self.steps < 1:
            raise ValueError('no repair steps completed')
        if any(not torch.isfinite(v).all() for v in self.learner.actor.state_dict().values()):
            raise ValueError('nonfinite repaired actor')
        if not self.finalized:
            # Critic and alpha optimizers are never touched. BC's encoder state
            # is also retained; only its now-stale actor momentum is removed.
            self.learner.actor_opt.state.clear()
            for parameter in self.learner.actor.parameters():
                self.learner.bc_opt.state.pop(parameter, None)
            self.learner.candidate_metadata.update(
                repair_steps=self.steps, protected_module_digests=self.fixed,
                stale_actor_optimizer_state_reset=True)
            self.finalized = True
        return dict(protected_modules_unchanged=True, temperature_unchanged=True,
                    sac_counters_unchanged=True, offline_actor_updates=self.learner.offline_actor_updates)

    def export_pair(self, directory):
        from .runtime import save_policy
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError('candidate output must be new')
        checks = self.verify_and_finalize()
        directory.mkdir(parents=True)
        self.learner.save(directory/'learner.pt')
        save_policy(self.learner, directory/'actor.pt')
        full = torch.load(directory/'learner.pt', map_location='cpu', weights_only=True)
        actor = torch.load(directory/'actor.pt', map_location='cpu', weights_only=True)
        for group in ('encoder', 'actor'):
            if state_digest(full['modules'][group]) != state_digest(actor[group]):
                raise ValueError('candidate pair does not match')
        for key in ('offline_actor_updates', 'execution_restriction', 'candidate_metadata'):
            if full[key] != actor[key]:
                raise ValueError('candidate pair metadata mismatch')
        report = dict(schema='omi-actor-repair-pair-v1', **checks, pair_exact=True,
                      critic_updates=self.learner.updates, actor_updates=self.learner.actor_updates,
                      execution_restriction=self.learner.execution_restriction,
                      files={n:hashlib.sha256((directory/n).read_bytes()).hexdigest() for n in ('learner.pt','actor.pt')},
                      provenance=self.learner.candidate_metadata)
        (directory/'candidate.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        return report


def prepare_continuation(candidate, output, *, backbone, coefficient=20., encoder_bc_regularization=5.):
    """Attach a fixed behavior reference without performing any training step."""
    from dataclasses import asdict
    from .config import Config
    from .learning import Learner
    from .runtime import save_policy, Policy
    candidate=Path(candidate);output=Path(output)
    if output.exists():raise FileExistsError('continuation output must be new')
    pair=json.loads((candidate/'candidate.json').read_text())
    for name in ('actor.pt','learner.pt'):
        if hashlib.sha256((candidate/name).read_bytes()).hexdigest()!=pair['files'][name]:
            raise ValueError('source candidate hash mismatch')
    data=torch.load(candidate/'learner.pt',map_location='cpu',weights_only=True)
    cfg=Config(**data['config']);learner=Learner(cfg,device='cpu',backbone_path=backbone,synthetic=data['synthetic']);learner.load(candidate/'learner.pt')
    before={name:state_digest(getattr(learner,name).state_dict()) for name in (*ActorRepair.fixed_modules,'actor')}
    counts=(learner.updates,learner.actor_updates,learner.bc_updates,learner.offline_actor_updates)
    learner.install_policy_reference(coefficient=coefficient,encoder_bc_regularization=encoder_bc_regularization)
    assert cfg.fingerprint==learner.cfg.fingerprint
    assert counts==(learner.updates,learner.actor_updates,learner.bc_updates,learner.offline_actor_updates)
    assert all(before[n]==state_digest(getattr(learner,n).state_dict()) for n in before)
    output.mkdir(parents=True)
    learner.save(output/'learner.pt');save_policy(learner,output/'actor.pt')
    (output/'config.json').write_text(json.dumps(dict(schema='omi-a-insertion-config-file-v1',config=asdict(learner.cfg)),indent=2)+'\n')
    restored=Learner(learner.cfg,device='cpu',backbone_path=backbone,synthetic=learner.synthetic);restored.load(output/'learner.pt')
    policy=Policy.load(output/'actor.pt',allow_synthetic=learner.synthetic)
    for name in ('encoder','actor'):
        assert state_digest(getattr(restored,name).state_dict())==state_digest(getattr(policy,name).state_dict())
    report=dict(schema='omi-actor-repair-continuation-v1',source_candidate=str(candidate),source_files=pair['files'],
                pair_exact=True,all_current_network_weights_unchanged=True,all_counters_unchanged=True,
                critic_updates=learner.updates,actor_updates=learner.actor_updates,offline_actor_updates=learner.offline_actor_updates,
                policy_reference_coefficient=coefficient,encoder_bc_regularization=encoder_bc_regularization,
                execution_restriction=learner.execution_restriction,execution_qualified=False,
                files={n:hashlib.sha256((output/n).read_bytes()).hexdigest() for n in ('actor.pt','learner.pt','config.json')})
    (output/'candidate.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main(argv=None):
    import argparse
    p=argparse.ArgumentParser(description='Prepare offline candidate continuation with a fixed policy reference; no hardware.')
    p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backbone',type=Path,required=True);p.add_argument('--coefficient',type=float,default=20.)
    p.add_argument('--encoder-bc',type=float,default=5.)
    args=p.parse_args(argv)
    print(json.dumps(prepare_continuation(args.candidate,args.output,backbone=args.backbone,
                                        coefficient=args.coefficient,encoder_bc_regularization=args.encoder_bc),indent=2))


if __name__=='__main__':main()
