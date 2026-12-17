"""Portable actor-only inference and bounded asynchronous-update accounting.
No ROS imports, SDK connections, publishers, or automatic device selection.
"""
from dataclasses import asdict
from pathlib import Path
import os
import hashlib
import json
import torch
from .config import Config
from .networks import Encoder,Actor
from .contracts import validate_observation


def save_policy(learner,path):
    if any(not bool(torch.isfinite(v).all()) for m in [learner.encoder,learner.actor] for v in m.state_dict().values()):raise ValueError('nonfinite policy state cannot be exported')
    learner._check_protected_reference()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.pending')
    bc_updates=int(getattr(learner,'bc_updates',0));updates=int(learner.updates)
    torch.save(dict(schema='omi-a-insertion-policy-v1',config=asdict(learner.cfg),contract=learner.cfg.fingerprint,
                    synthetic=learner.synthetic,backbone_sha256=learner.encoder.backbone_hash,
                    encoder=learner.encoder.state_dict(),actor=learner.actor.state_dict(),
                    learner_updates=updates,bc_updates=bc_updates,actor_updates=int(getattr(learner,'actor_updates',0)),
                    offline_actor_updates=int(getattr(learner,'offline_actor_updates',0)),
                    candidate_metadata=getattr(learner,'candidate_metadata',None),
                    execution_restriction=getattr(learner,'execution_restriction',None),
                    training_stage='sac' if updates else 'bc' if bc_updates else 'untrained'),temp)
    os.replace(temp,path)


def validate_policy_pair(learner,data,*,initialize_from_bc=False):
    """Check behavior tensors AND training/provenance metadata before seeding."""
    if data.get('schema')!='omi-a-insertion-policy-v1' or data.get('contract')!=learner.cfg.fingerprint:
        raise ValueError('initial policy contract mismatch')
    if data.get('synthetic')!=learner.synthetic or data.get('backbone_sha256')!=learner.encoder.backbone_hash:
        raise ValueError('initial policy source/backbone mismatch')
    initial_cfg=Config(**data['config']);expected=asdict(learner.cfg)
    if initialize_from_bc:
        migration=learner.initialization or {}
        if migration.get('kind')!='EXPLICIT_BC_TO_SAC_TRAINING_SETTINGS':raise ValueError('explicit BC migration proof required')
        for key,value in migration['changes'].items():expected[key]=value['before']
    if asdict(initial_cfg)!=expected:raise ValueError('initial learner/policy configuration mismatch')
    actor_count=int(data.get('actor_updates',max(0,data['learner_updates']//initial_cfg.actor_update_every-initial_cfg.actor_warmup_updates//initial_cfg.actor_update_every)))
    if (data['learner_updates']!=learner.updates or actor_count!=learner.actor_updates or int(data.get('bc_updates',0))!=learner.bc_updates):
        raise ValueError('initial learner/policy counter mismatch')
    if (int(data.get('offline_actor_updates',0))!=learner.offline_actor_updates
            or data.get('execution_restriction')!=learner.execution_restriction
            or data.get('candidate_metadata')!=learner.candidate_metadata):
        raise ValueError('initial learner/policy candidate provenance mismatch')
    for group in ('encoder','actor'):
        state=getattr(learner,group).state_dict()
        if set(state)!=set(data[group]) or any(not torch.equal(state[k].detach().cpu(),data[group][k].detach().cpu()) for k in state):
            raise ValueError('initial learner and initial policy weights differ')

def candidate_execution_allowed(path,data,approval,lineage=None):
    """Explicit, checkpoint-bound opt-in through the normal field qualification.

    This does not grant motion permission or start a process. Callers must
    obtain the operator's current approval and pass the ordinary field checks.
    """
    from .execution import REQUIRED_CHECKS
    protected=(data.get('execution_restriction')=='offline_bc_reference' or
               (data.get('candidate_metadata') or {}).get('method')=='protected_bc_start_v1')
    image_candidate = data.get('execution_restriction') == 'success_path_single_hil'
    if not image_candidate and data.get('execution_restriction') not in (None,'offline_actor_repair','offline_bc_reference'):return False
    flag='allow_protected_bc' if protected else 'allow_offline_actor_repair'
    operator_schema='omi-protected-bc-operator-approval-v1' if protected else 'omi-offline-candidate-operator-approval-v1'
    if image_candidate:
        flag = 'allow_success_path_single_hil'
        operator_schema = 'omi-success-path-operator-approval-v1'
    if not isinstance(approval,dict) or approval.get('schema')!='omi-a-execution-qualification-v1':return False
    if approval.get(flag) is not True or approval.get('operator_motion_authorized') is not True:return False
    if approval.get('physical_button_start_only') is not True or approval.get('assistant_start_authorized') is not False:return False
    checks=approval.get('checks')
    if approval.get('contract')!=data.get('contract') or not isinstance(checks,dict) or any(checks.get(k) is not True for k in REQUIRED_CHECKS):return False
    try:
        payload=Path(approval['operator_confirmation']).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=approval.get('operator_confirmation_sha256'):return False
        operator=json.loads(payload)
    except (OSError,KeyError,TypeError,ValueError):return False
    if not isinstance(operator,dict):return False
    if (operator.get('schema')!=operator_schema or operator.get('active') is not True
            or operator.get('candidate_sha256')!=approval.get('checkpoint_sha256')
            or operator.get(flag) is not True
            or operator.get('physical_button_start_only') is not True
            or operator.get('assistant_start_authorized') is not False):return False
    if image_candidate and (operator.get('max_episodes') != 1 or operator.get('max_episode_seconds') != 30
                            or approval.get('allow_online_descendants') is not False
                            or not operator.get('run_id') or operator['run_id'] != approval.get('run_id')):
        return False
    digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest==approval.get('checkpoint_sha256'):return True
    # A protected insertion policy is qualified one snapshot at a time.
    if protected or image_candidate:return False
    return bool(isinstance(lineage,dict) and approval.get('allow_online_descendants') is True
                and lineage.get('schema')=='omi-a-online-actor-index-v1'
                and lineage.get('initial_policy_sha256')==approval.get('checkpoint_sha256')
                and lineage.get('sha256')==digest and lineage.get('contract')==data.get('contract')
                and lineage.get('backbone_sha256')==data.get('backbone_sha256')
                and lineage.get('learner_updates')==data.get('learner_updates')
                and lineage.get('actor_updates')==data.get('actor_updates')
                and lineage.get('offline_actor_updates')==data.get('offline_actor_updates')
                and lineage.get('execution_restriction')==data.get('execution_restriction'))


class Policy:
    @classmethod
    def load(cls,path,*,device='cpu',allow_synthetic=False,for_execution=False,candidate_approval=None,lineage=None):
        data=torch.load(path,map_location=device,weights_only=True)
        if data.get('schema')!='omi-a-insertion-policy-v1':raise ValueError('not a first A-frame actor bundle')
        protected=(data.get('execution_restriction')=='offline_bc_reference' or
                   (data.get('candidate_metadata') or {}).get('method')=='protected_bc_start_v1')
        image_candidate = data.get('execution_restriction') == 'success_path_single_hil'
        if image_candidate != ('success_path_image_head' in data):
            raise ValueError('image correction and execution restriction must match')
        approach_candidate = 'fixture_approach_head' in data
        if approach_candidate and not image_candidate:
            raise ValueError('fixture approach head requires single-episode image policy restriction')
        expected_method = 'fixture_approach_image_action_v1' if approach_candidate else 'success_path_image_action_v1'
        if image_candidate and (data.get('candidate_metadata') or {}).get('method') != expected_method:
            raise ValueError('image correction provenance missing')
        if protected:
            cfg=Config(**data['config']);metadata=data.get('candidate_metadata') or {}
            if (not cfg.freeze_encoder or cfg.policy_reference_coefficient<=0
                    or data.get('execution_restriction') not in (None,'offline_bc_reference')
                    or metadata.get('method')!='protected_bc_start_v1'
                    or metadata.get('policy_reference',{}).get('coefficient')!=cfg.policy_reference_coefficient):
                raise ValueError('protected BC configuration/provenance mismatch')
            data['execution_restriction']=data.get('execution_restriction') or 'offline_bc_reference'
        if for_execution and (data.get('execution_restriction') or data.get('offline_actor_updates',0)):
            if not candidate_execution_allowed(path,data,candidate_approval,lineage):
                kind='protected BC' if protected else 'offline actor repair'
                raise ValueError(kind+' candidate has not been qualified for robot execution')
        if data['synthetic'] and (for_execution or not allow_synthetic):raise ValueError('synthetic software-test policy cannot be deployed')
        cfg=Config(**data['config'])
        if for_execution and not cfg.training_ready:raise ValueError('live observation/control pipeline has not been qualified')
        if for_execution and int(data.get('learner_updates',0))+int(data.get('bc_updates',0))<=0:raise ValueError('untrained policy checkpoint cannot be executed')
        if data['contract']!=cfg.fingerprint:raise ValueError('policy contract fingerprint mismatch')
        self=cls()
        self.approach_head=None
        self.image_head=None
        if image_candidate:
            raw=data['success_path_image_head']
            shapes={'mx':(768,), 'my':(2,), 'coef':(768,2)}
            if cfg.image_size!=128 or set(raw)!=set(shapes) or any(
                not torch.is_tensor(raw[k]) or tuple(raw[k].shape)!=shape or not torch.isfinite(raw[k]).all()
                for k,shape in shapes.items()
            ):
                raise ValueError('invalid image correction head')
            self.image_head={k:v.detach().cpu().numpy() for k,v in raw.items()}
        if approach_candidate:
            raw = data['fixture_approach_head']
            shapes = {'mu': (768,), 'bias': (3,), 'coef': (768, 3)}
            if cfg.hz!=10 or cfg.action_translation_m!=.003 or not isinstance(raw,dict) or set(raw)!=set(shapes) or any(
                    not torch.is_tensor(raw[k]) or not raw[k].is_floating_point() or
                    tuple(raw[k].shape)!=shape or not torch.isfinite(raw[k]).all() for k,shape in shapes.items()):
                raise ValueError('invalid fixture approach readout')
            self.approach_head={k:v.detach().cpu().numpy() for k,v in raw.items()}
        self.cfg=cfg;self.device=torch.device(device)
        self.encoder=Encoder(cfg,synthetic=data['synthetic'],restoring=True).to(device)
        self.encoder.load_state_dict(data['encoder'],strict=True);self.encoder.eval().requires_grad_(False)
        if protected:
            from .actor_repair import state_digest
            if state_digest(self.encoder.state_dict())!=data['candidate_metadata']['policy_reference'].get('encoder_sha256'):
                raise ValueError('protected BC encoder provenance mismatch')
        self.encoder.backbone_hash=data.get('backbone_sha256')
        self.actor=Actor(cfg).to(device);self.actor.load_state_dict(data['actor'],strict=True);self.actor.eval().requires_grad_(False)
        if any(not bool(torch.isfinite(v).all()) for m in [self.encoder,self.actor] for v in m.state_dict().values()):raise ValueError('nonfinite policy checkpoint')
        self.version=data['learner_updates'];self.bc_updates=int(data.get('bc_updates',0));self.actor_updates=int(data.get('actor_updates',max(0,self.version//cfg.actor_update_every-cfg.actor_warmup_updates//cfg.actor_update_every)));self.training_stage=data.get('training_stage','sac' if self.version else 'unknown')
        self.offline_actor_updates=int(data.get('offline_actor_updates',0));self.execution_restriction=data.get('execution_restriction');self.candidate_metadata=data.get('candidate_metadata')
        return self

    def warm_up(self):
        """Initialize the deterministic inference path before opening live input interfaces."""
        import numpy as np
        cfg = self.cfg
        observation = dict(
            rgb=np.zeros((3, 3, cfg.image_size, cfg.image_size), np.uint8),
            state=np.zeros((cfg.history, cfg.state_dim), np.float32),
            state_mask=np.zeros((cfg.history, cfg.state_dim), bool),
            tactile=np.zeros((2, cfg.tactile_channels, *cfg.tactile_hw), np.float32),
            tactile_mask=np.zeros((2, cfg.tactile_channels), bool),
        )
        self.act(observation, deterministic=True)

    @torch.inference_mode()
    def act(self,observation,*,deterministic=True):
        validate_observation(observation,self.cfg)
        obs={k:torch.as_tensor(observation[k],device=self.device)[None] for k in ['rgb','state','state_mask','tactile','tactile_mask']}
        if self.image_head is not None and not deterministic:
            raise ValueError('image correction was qualified for deterministic inference only')
        action=self.actor(self.encoder(obs),deterministic=deterministic)[0][0].cpu().numpy()
        if self.image_head is not None:
            import numpy as np
            pixels=observation['rgb'].reshape(3,3,16,8,16,8).mean(axis=(3,5))
            gray=np.einsum('vcyx,c->vyx',pixels,[.299,.587,.114])
            gray-=gray.mean(axis=(1,2),keepdims=True)
            gray/=np.maximum(8.,gray.std(axis=(1,2),keepdims=True))
            head=self.image_head
            delta=(gray.ravel()-head['mx'])@head['coef']+head['my']
            delta*=min(1.,.1/max(float(np.linalg.norm(delta)),1e-8))
            action[:2]=np.clip(action[:2]+delta,-1,1)
            if self.approach_head is not None:
                head=self.approach_head
                estimate=(gray.ravel()-head['mu'])@head['coef']+head['bias']
                depth=estimate[0]  # millimetres, negative outside the aperture
                target=estimate[1:]  # desired transverse translation, normalized A axes
                axial=action[2]
                strength=np.clip((-depth-1.)/4.,0,1)*np.clip((30.+depth)/8.,0,1)*np.clip(axial/.1,0,1)
                target_norm=np.linalg.norm(target)
                target=target*min(1.,.16/max(1e-9,target_norm))
                correction=target-action[:2]
                action[:2]+=strength*correction*min(1.,.16/max(1e-9,np.linalg.norm(correction)))
                # 1 normalized translation == 30 mm/s on the trained fixture.
                offset_weight=np.clip((target_norm*30.-1.5)/2.,0,1)
                axial_cap=np.clip(-depth*.6,2.,8.)/30.
                action[2]-=strength*offset_weight*max(axial-axial_cap,0.)
        return action

class UpdateBudget:
    """One credit per accepted transition times UTD. Never backlog without bound."""
    def __init__(self,updates_per_transition=4,max_pending=64):
        if updates_per_transition<1 or max_pending<1:raise ValueError('invalid update budget')
        self.ratio=updates_per_transition;self.maximum=max_pending;self.pending=0;self.accepted=0;self.dropped=0;self.completed=0
    def observe(self,accepted_transitions):
        if type(accepted_transitions) is not int or accepted_transitions<0:raise ValueError('invalid transition count')
        self.accepted+=accepted_transitions;wanted=self.pending+accepted_transitions*self.ratio
        self.dropped+=max(0,wanted-self.maximum);self.pending=min(wanted,self.maximum)
    def claim(self,maximum=8):
        if maximum<1:raise ValueError('invalid update chunk')
        n=min(self.pending,maximum);self.pending-=n;self.completed+=n;return n



from .timing import check_host_timing  # retain the public helper
