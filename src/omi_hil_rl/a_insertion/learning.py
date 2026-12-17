"""Demonstration warm-start and ensemble SAC, independent of legacy learners."""
import copy,hashlib
from pathlib import Path
from dataclasses import asdict,replace
import torch
from torch.nn import functional as F
from .networks import Encoder,Actor,Critics
from .config import Config


def tensors(batch,device):
    return {k:tensors(v,device) if isinstance(v,dict) else torch.as_tensor(v,device=device) for k,v in batch.items()}

class Learner:
    def __init__(self,cfg,*,device='cpu',backbone_path=None,synthetic=False):
        self.cfg=cfg;self.device=torch.device(device);self.synthetic=synthetic
        encoder=Encoder(cfg,backbone_path=backbone_path,synthetic=synthetic)
        self._initialize_modules(cfg,encoder,Actor(cfg))

    def _initialize_modules(self,cfg,encoder,actor):
        device=self.device
        self.encoder=encoder.to(device)
        self.actor=actor.to(device);self.critics=Critics(cfg).to(device)
        self.target_encoder=copy.deepcopy(self.encoder).requires_grad_(False).eval()
        self.target_critics=copy.deepcopy(self.critics).requires_grad_(False).eval()
        enc=[p for p in self.encoder.parameters() if p.requires_grad]
        self.critic_opt=torch.optim.Adam(enc+list(self.critics.parameters()),lr=cfg.learning_rate)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=cfg.learning_rate*cfg.actor_learning_rate_scale)
        self.bc_opt=torch.optim.Adam(enc+list(self.actor.parameters()),lr=cfg.learning_rate)
        self.log_alpha=torch.tensor(cfg.initial_alpha,device=device).log().requires_grad_()
        self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=cfg.learning_rate)
        self.updates=0;self.bc_updates=0;self.actor_updates=0;self.initialization=None
        self.offline_actor_updates=0;self.candidate_metadata=None;self.execution_restriction=None
        self.reference_encoder=None;self.reference_actor=None
        # Keep optimizer group layout compatible with old checkpoints. Frozen
        # parameters receive no gradients, including when Adam has old state.
        if cfg.freeze_encoder:self.encoder.requires_grad_(False)

    def install_bc_reference(self,*,coefficient=20.,provenance):
        """Protect an intact BC start; no SAC/repair steps or weight changes."""
        if (self.updates or self.actor_updates or self.offline_actor_updates or self.bc_updates<1
                or self.execution_restriction is not None or self.cfg.policy_reference_coefficient
                or self.critic_opt.state or self.actor_opt.state or self.alpha_opt.state):
            raise ValueError('protected start requires an unmodified BC-only learner')
        if coefficient<=0:raise ValueError('positive reference coefficient required')
        cfg=replace(self.cfg,freeze_encoder=True,policy_reference_coefficient=coefficient,
                    encoder_bc_regularization=0.)
        self.reference_encoder=copy.deepcopy(self.encoder).eval().requires_grad_(False)
        self.reference_actor=copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.cfg=cfg;self.encoder.requires_grad_(False)
        self.execution_restriction='offline_bc_reference'
        from .actor_repair import state_digest
        self.candidate_metadata=dict(method='protected_bc_start_v1',provenance=copy.deepcopy(provenance),
            source_sac_updates=0,source_actor_updates=0,source_bc_updates=self.bc_updates,
            policy_reference=dict(coefficient=coefficient,encoder_bc_regularization=0.,
                encoder_sha256=state_digest(self.reference_encoder.state_dict()),
                actor_sha256=state_digest(self.reference_actor.state_dict())))

    def _check_encoder_freeze(self):
        if self.cfg.freeze_encoder and any(p.requires_grad for p in self.encoder.parameters()):
            raise ValueError('configured frozen encoder was unfrozen')
        protected=(self.execution_restriction=='offline_bc_reference' or
                   (self.candidate_metadata or {}).get('method')=='protected_bc_start_v1')
        if protected and (not self.cfg.freeze_encoder or self.cfg.policy_reference_coefficient<=0
                          or self.execution_restriction!='offline_bc_reference'
                          or (self.candidate_metadata or {}).get('method')!='protected_bc_start_v1'
                          or self.candidate_metadata.get('policy_reference',{}).get('coefficient')!=self.cfg.policy_reference_coefficient):
            raise ValueError('protected BC settings or restriction were removed')

    def _check_protected_reference(self):
        self._check_encoder_freeze()
        if (self.candidate_metadata or {}).get('method')!='protected_bc_start_v1':return
        from .actor_repair import state_digest
        proof=self.candidate_metadata.get('policy_reference',{})
        if (self.reference_encoder is None or self.reference_actor is None
                or state_digest(self.encoder.state_dict())!=proof.get('encoder_sha256')
                or state_digest(self.target_encoder.state_dict())!=proof.get('encoder_sha256')
                or state_digest(self.reference_encoder.state_dict())!=proof.get('encoder_sha256')
                or state_digest(self.reference_actor.state_dict())!=proof.get('actor_sha256')):
            raise ValueError('protected BC encoder/reference provenance mismatch')

    def install_policy_reference(self,*,coefficient,encoder_bc_regularization=0.):
        """Explicit candidate-only migration; snapshot its corrected behavior.

        No optimizer/counter/target reset. The reference stays fixed across SAC
        updates and checkpoints. It constrains both encoder and actor changes.
        """
        if self.execution_restriction!='offline_actor_repair' or self.offline_actor_updates<1:
            raise ValueError('policy reference requires an offline-repaired candidate')
        cfg=replace(self.cfg,policy_reference_coefficient=coefficient,encoder_bc_regularization=encoder_bc_regularization)
        if coefficient<=0:raise ValueError('positive reference coefficient required')
        self.reference_encoder=copy.deepcopy(self.encoder).eval().requires_grad_(False)
        self.reference_actor=copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.cfg=cfg
        from .actor_repair import state_digest
        self.candidate_metadata['policy_reference']=dict(
            coefficient=coefficient,encoder_bc_regularization=encoder_bc_regularization,
            source_sac_updates=self.updates,source_offline_actor_updates=self.offline_actor_updates,
            encoder_sha256=state_digest(self.reference_encoder.state_dict()),
            actor_sha256=state_digest(self.reference_actor.state_dict()))

    @property
    def alpha(self):return self.log_alpha.exp().detach()

    @property
    def policy_reference_fingerprint(self):
        proof=(self.candidate_metadata or {}).get('policy_reference')
        if not self.cfg.policy_reference_coefficient or not proof:return None
        value=':'.join([self.cfg.fingerprint,proof['encoder_sha256'],proof['actor_sha256']])
        return hashlib.sha256(value.encode()).hexdigest()

    def batch(self,batch):
        expected=batch.get('visual_cache_backbone_sha256')
        if 'visual_maps' in batch['obs'] and (not expected or expected!=self.encoder.backbone_hash):
            raise ValueError('cached visual features do not match immutable encoder')
        reference=batch.get('policy_reference_cache_sha256')
        if 'reference_action' in batch['obs'] and (not reference or reference!=self.policy_reference_fingerprint):
            raise ValueError('cached policy reference does not match learner')
        return tensors({k:v for k,v in batch.items() if k not in ('visual_cache_backbone_sha256','policy_reference_cache_sha256')},self.device)

    def bc_step(self,batch):
        if (self.candidate_metadata or {}).get('method')=='protected_bc_start_v1':
            raise ValueError('protected BC start uses SAC updates, not additional bc_step')
        self._check_encoder_freeze()
        b=self.batch(batch);use=b['human'].reshape(-1).bool()
        if not bool(use.any()):raise ValueError('BC requires actual human actions')
        self.encoder.train();self.actor.train()
        h=self.encoder(b['obs']);pred,_=self.actor(h,deterministic=True)
        loss=F.mse_loss(pred[use],b['action'][use].float())
        if not torch.isfinite(loss):raise ValueError('nonfinite BC loss')
        self.bc_opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in self.bc_opt.param_groups for p in g['params']],10.)
        self.bc_opt.step();self.bc_updates+=1
        # Warm-start changes representation; initialize target networks to current state.
        self.target_encoder.load_state_dict(self.encoder.state_dict());self.target_critics.load_state_dict(self.critics.state_dict())
        return {'bc_loss':float(loss.detach())}

    def _actor_imitation_loss(self, mean, batch, human):
        return F.mse_loss(mean[human], batch['action'][human].float())

    def update(self,batch,*,critic_only=False):
        if type(critic_only) is not bool:raise ValueError('critic_only must be an explicit boolean')
        if critic_only and not self.cfg.freeze_encoder:raise ValueError('critic-only updates require a frozen encoder')
        self._check_encoder_freeze()
        b=self.batch(batch);self.encoder.train();self.critics.train();self.actor.train()
        warming=self.updates<self.cfg.actor_warmup_updates
        reference_action=None
        if self.cfg.policy_reference_coefficient:
            if self.reference_encoder is None or self.reference_actor is None:
                raise ValueError('policy reference weights missing')
            if 'reference_action' in b['obs']:
                reference_action=b['obs']['reference_action'].detach()
                if reference_action.shape!=(len(b['action']),6) or not torch.isfinite(reference_action).all() or bool((reference_action.abs()>1+1e-6).any()):
                    raise ValueError('invalid cached reference actions')
            else:
                with torch.no_grad():
                    reference_action,_=self.reference_actor(self.reference_encoder(b['obs']),deterministic=True)
        with torch.no_grad():
            next_online=self.encoder(b['next_obs']);a,logp=self.actor(next_online)
            next_target=self.target_encoder(b['next_obs']);q=self.target_critics(next_target,a)
            subset=torch.randperm(self.cfg.critics,device=self.device)[:2]
            v=q[:,subset].min(-1,keepdim=True).values-self.alpha*logp
            target=b['reward']+b['discount']*b['bootstrap']*v
        # Policy behavior also depends on the shared encoder. Keep both encoder
        # and actor fixed while initially random critics warm up.
        if warming:
            with torch.no_grad():h=self.encoder(b['obs'])
        else:h=self.encoder(b['obs'])
        q=self.critics(h,b['action'].float());td_loss=(q-target).square().mean();loss=td_loss
        encoder_reference=torch.zeros((),device=self.device);encoder_bc=torch.zeros((),device=self.device)
        if not warming and (reference_action is not None or self.cfg.encoder_bc_regularization):
            flags=[p.requires_grad for p in self.actor.parameters()]
            try:
                self.actor.requires_grad_(False)
                mean_for_encoder,_=self.actor(h,deterministic=True)
            finally:
                for parameter,flag in zip(self.actor.parameters(),flags):parameter.requires_grad_(flag)
            if reference_action is not None:
                encoder_reference=F.mse_loss(mean_for_encoder,reference_action)
                loss=loss+self.cfg.policy_reference_coefficient*encoder_reference
            human=b['human'].reshape(-1).bool()
            if bool(human.any()) and self.cfg.encoder_bc_regularization:
                encoder_bc=F.mse_loss(mean_for_encoder[human],b['action'][human].float())
                loss=loss+self.cfg.encoder_bc_regularization*encoder_bc
        if not torch.isfinite(loss):raise ValueError('nonfinite critic loss')
        self.critic_opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in self.critic_opt.param_groups for p in g['params']],10.)
        self.critic_opt.step();self.updates+=1
        metrics={'critic_loss':float(td_loss.detach()),'critic_total_loss':float(loss.detach()),
                 'encoder_reference_loss':float(encoder_reference.detach()),'encoder_bc_loss':float(encoder_bc.detach()),
                 'target_q':float(target.mean()),'alpha':float(self.alpha),
                 'critic_warmup':warming,'actor_updates':self.actor_updates,'critic_only':critic_only}
        if not critic_only and not warming and self.updates%self.cfg.actor_update_every==0:
            with torch.no_grad():h=self.encoder(b['obs'])
            self.critics.requires_grad_(False)
            try:
                a,logp=self.actor(h);q=self.critics(h,a).mean(-1,keepdim=True)
                actor_loss=(self.alpha*logp-q).mean()
                human=b['human'].reshape(-1).bool();bc=torch.zeros((),device=self.device)
                if bool(human.any()):
                    mean,_=self.actor(h,deterministic=True);bc=self._actor_imitation_loss(mean,b,human)
                    actor_loss=actor_loss+self.cfg.bc_regularization*bc
                actor_reference=torch.zeros((),device=self.device)
                if reference_action is not None:
                    mean,_=self.actor(h,deterministic=True)
                    actor_reference=F.mse_loss(mean,reference_action)
                    actor_loss=actor_loss+self.cfg.policy_reference_coefficient*actor_reference
                if not torch.isfinite(actor_loss):raise ValueError('nonfinite actor loss')
                self.actor_opt.zero_grad(set_to_none=True);actor_loss.backward();torch.nn.utils.clip_grad_norm_(self.actor.parameters(),10.);self.actor_opt.step();self.actor_updates+=1
            finally:self.critics.requires_grad_(True)
            alpha_loss=-(self.log_alpha*(logp.detach()-6.)).mean()
            self.alpha_opt.zero_grad(set_to_none=True);alpha_loss.backward();self.alpha_opt.step()
            with torch.no_grad():self.log_alpha.clamp_(-12,1.)
            metrics.update(actor_loss=float(actor_loss.detach()),bc_regularization=float(bc.detach()),
                           actor_reference_loss=float(actor_reference.detach()),actor_updates=self.actor_updates)
        with torch.no_grad():
            for online,target in [(self.encoder,self.target_encoder),(self.critics,self.target_critics)]:
                for src,dst in zip(online.parameters(),target.parameters()):
                    if src.requires_grad:dst.lerp_(src,self.cfg.tau)
                for src,dst in zip(online.buffers(),target.buffers()):dst.copy_(src)
        return metrics

    @torch.inference_mode()
    def act(self,observation,*,deterministic=True):
        self.encoder.eval();self.actor.eval()
        obs={k:torch.as_tensor(v,device=self.device)[None] for k,v in observation.items()}
        return self.actor(self.encoder(obs),deterministic=deterministic)[0][0].cpu().numpy()

    def save(self,path):
        self._check_protected_reference()
        reference=None
        if self.cfg.policy_reference_coefficient:
            if self.reference_encoder is None or self.reference_actor is None:raise ValueError('policy reference weights missing')
            reference=dict(contract=self.cfg.fingerprint,encoder=self.reference_encoder.state_dict(),actor=self.reference_actor.state_dict())
        torch.save(dict(schema='omi-a-insertion-learner-v1',config=asdict(self.cfg),contract=self.cfg.fingerprint,
                        synthetic=self.synthetic,backbone_sha256=self.encoder.backbone_hash,
                        updates=self.updates,bc_updates=self.bc_updates,actor_updates=self.actor_updates,initialization=self.initialization,
                        offline_actor_updates=self.offline_actor_updates,candidate_metadata=self.candidate_metadata,
                        execution_restriction=self.execution_restriction,
                        policy_reference=reference,
                        modules={n:getattr(self,n).state_dict() for n in ['encoder','actor','critics','target_encoder','target_critics']},
                        optimizers={n:getattr(self,n).state_dict() for n in ['actor_opt','critic_opt','bc_opt','alpha_opt']},
                        log_alpha=self.log_alpha.detach().cpu(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else []),path)

    def load(self,path,*,initialize_from_bc=False):
        data=torch.load(path,map_location=self.device,weights_only=True)
        if data.get('schema')!='omi-a-insertion-learner-v1' or data['contract']!=self.cfg.fingerprint or data['synthetic']!=self.synthetic or data['backbone_sha256']!=self.encoder.backbone_hash:
            raise ValueError('checkpoint contract/backbone mismatch')
        source_cfg=Config(**data['config']);source=asdict(source_cfg);current=asdict(self.cfg)
        changed={k:dict(before=source[k],after=current[k]) for k in current if source[k]!=current[k]}
        if initialize_from_bc:
            if data.get('execution_restriction') or (data.get('candidate_metadata') or {}).get('method')=='protected_bc_start_v1':
                raise ValueError('restricted candidate cannot be reinitialized as original BC')
            if data['updates']!=0 or data.get('bc_updates',0)<1:raise ValueError('training configuration migration requires a trained BC-only source')
            if set(changed)-{'actor_warmup_updates','actor_learning_rate_scale','actor_log_std_max','bc_regularization'}:raise ValueError('BC migration may change only declared SAC stabilization settings')
        elif changed:raise ValueError('learner configuration mismatch; explicit migration required')
        for n,state in data['modules'].items():getattr(self,n).load_state_dict(state)
        for n,state in data['optimizers'].items():getattr(self,n).load_state_dict(state)
        with torch.no_grad():self.log_alpha.copy_(data['log_alpha'])
        torch.set_rng_state(data['torch_rng'].cpu())
        if self.device.type=='cuda' and data.get('cuda_rng'):torch.cuda.set_rng_state_all([s.cpu() for s in data['cuda_rng']])
        self.updates=data['updates'];self.bc_updates=data['bc_updates']
        self.actor_updates=int(data.get('actor_updates',max(0,self.updates//source_cfg.actor_update_every-source_cfg.actor_warmup_updates//source_cfg.actor_update_every)))
        self.initialization=data.get('initialization')
        self.offline_actor_updates=int(data.get('offline_actor_updates',0))
        self.candidate_metadata=copy.deepcopy(data.get('candidate_metadata'))
        self.execution_restriction=data.get('execution_restriction') or ('offline_actor_repair' if self.offline_actor_updates else None)
        if (self.candidate_metadata or {}).get('method')=='protected_bc_start_v1':
            self.execution_restriction=self.execution_restriction or 'offline_bc_reference'
        if self.cfg.freeze_encoder:self.encoder.requires_grad_(False)
        self.reference_encoder=self.reference_actor=None
        if self.cfg.policy_reference_coefficient:
            reference=data.get('policy_reference')
            if not reference or reference.get('contract')!=self.cfg.fingerprint:
                raise ValueError('policy reference weights missing or contract mismatch')
            self.reference_encoder=copy.deepcopy(self.encoder).eval().requires_grad_(False)
            self.reference_actor=copy.deepcopy(self.actor).eval().requires_grad_(False)
            self.reference_encoder.load_state_dict(reference['encoder']);self.reference_actor.load_state_dict(reference['actor'])
            from .actor_repair import state_digest
            proof=(self.candidate_metadata or {}).get('policy_reference',{})
            if (proof.get('encoder_sha256')!=state_digest(self.reference_encoder.state_dict()) or
                    proof.get('actor_sha256')!=state_digest(self.reference_actor.state_dict())):
                raise ValueError('policy reference provenance mismatch')
        self._check_protected_reference()
        if initialize_from_bc:
            for group in self.actor_opt.param_groups:group['lr']=self.cfg.learning_rate*self.cfg.actor_learning_rate_scale
            self.initialization=dict(kind='EXPLICIT_BC_TO_SAC_TRAINING_SETTINGS',source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),changes=changed)
