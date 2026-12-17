"""Prepare an intact, protected BC start; no ROS, SDK, training or motion."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json

import torch

from .config import Config
from .learning import Learner
from .runtime import Policy, save_policy, validate_policy_pair
from .actor_repair import state_digest
from .execution import REQUIRED_CHECKS


def prepare_bc_start(actor, learner_path, output, *, backbone, online_run, coefficient=20.):
    actor, learner_path, output, online_run = map(Path, (actor, learner_path, output, online_run))
    if output.exists():raise FileExistsError('protected BC output must be new')
    if online_run.exists():raise FileExistsError('protected BC online run must be new')
    source_hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (actor,learner_path)}
    full=torch.load(learner_path,map_location='cpu',weights_only=True)
    policy_data=torch.load(actor,map_location='cpu',weights_only=True)
    original_cfg=Config(**full['config'])
    original=Learner(original_cfg,device='cpu',backbone_path=backbone,synthetic=full['synthetic'])
    original.load(learner_path);validate_policy_pair(original,policy_data)
    if (original.updates or original.actor_updates or original.offline_actor_updates
            or original.bc_updates<1 or original.execution_restriction
            or original.critic_opt.state or original.actor_opt.state or original.alpha_opt.state):
        raise ValueError('fresh start requires intact BC with no prior SAC optimizer state')
    before={name:state_digest(getattr(original,name).state_dict())
            for name in ('encoder','actor','critics','target_encoder','target_critics')}
    cfg=replace(original_cfg,actor_warmup_updates=1000,actor_learning_rate_scale=.1,
                actor_log_std_max=-2.3,bc_regularization=5.)
    learner=Learner(cfg,device='cpu',backbone_path=backbone,synthetic=full['synthetic'])
    learner.load(learner_path,initialize_from_bc=True)
    learner.install_bc_reference(coefficient=coefficient,provenance=dict(
        source_hashes=source_hashes,fresh_online_run=str(online_run.resolve()),
        data_policy='fresh_online_only; no historical RL seeds',source_sac_updates=0))
    assert all(state_digest(getattr(learner,n).state_dict())==digest for n,digest in before.items())
    output.mkdir(parents=True)
    learner.save(output/'learner.pt');save_policy(learner,output/'actor.pt')
    (output/'config.json').write_text(json.dumps(dict(schema='omi-a-insertion-config-file-v1',
        config=asdict(learner.cfg)),indent=2)+'\n')
    restored=Learner(learner.cfg,device='cpu',backbone_path=backbone,synthetic=full['synthetic'])
    restored.load(output/'learner.pt')
    saved=torch.load(output/'actor.pt',map_location='cpu',weights_only=True)
    validate_policy_pair(restored,saved)
    Policy.load(output/'actor.pt',allow_synthetic=full['synthetic'])
    try:Policy.load(output/'actor.pt',for_execution=True,allow_synthetic=full['synthetic'])
    except ValueError as exc:
        if 'protected BC' not in str(exc):raise
    else:raise AssertionError('unqualified protected BC candidate must not execute')
    files={n:hashlib.sha256((output/n).read_bytes()).hexdigest() for n in ('actor.pt','learner.pt','config.json')}
    report=dict(schema='omi-protected-bc-start-v1',source_hashes=source_hashes,files=files,
        behavior_tensors_exact_original_bc=True,all_current_networks_unchanged=True,
        critic_updates=0,actor_updates=0,bc_updates=learner.bc_updates,offline_actor_updates=0,
        freeze_encoder=True,policy_reference_coefficient=coefficient,
        actor_bc_regularization=learner.cfg.bc_regularization,critic_warmup=learner.cfg.actor_warmup_updates,
        execution_restriction=learner.execution_restriction,execution_qualified=False,
        online_run=str(online_run.resolve()),online_pool_created=False,online_episodes=0,
        historical_online_seed_runs=[],robot_connected=False,training_started=False,
        critic_source='Original BC learner: zero SAC updates and empty critic optimizer; no production SAC weights.')
    (output/'candidate.json').write_text(json.dumps(report,indent=2)+'\n')
    qualification=dict(schema='omi-a-execution-qualification-v1',contract=cfg.fingerprint,
        checkpoint_sha256=files['actor.pt'],checks={k:False for k in REQUIRED_CHECKS},
        profile_sha256=None,timing_profile_sha256=None,allow_protected_bc=False,
        allow_online_descendants=False,operator_motion_authorized=False,
        physical_button_start_only=True,assistant_start_authorized=False,
        operator_confirmation=None,operator_confirmation_sha256=None)
    (output/'qualification.template.json').write_text(json.dumps(qualification,indent=2)+'\n')
    (output/'operator_confirmation.template.json').write_text(json.dumps(dict(
        schema='omi-protected-bc-operator-approval-v1',active=False,
        candidate_sha256=files['actor.pt'],allow_protected_bc=False,
        physical_button_start_only=True,assistant_start_authorized=False),indent=2)+'\n')
    for path,digest in source_hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    return report


def prepare_refined_bc_start(actor,learner_path,source_bc_learner,output,*,backbone,online_run,coefficient=20.):
    """Account for supervised BC refinement without laundering any SAC history.

    Preserves the complete refined behavior pair; changes only future SAC
    settings and installs a new immutable reference. Never trains or executes.
    """
    actor,learner_path,source_bc_learner,output,online_run=map(Path,
        (actor,learner_path,source_bc_learner,output,online_run))
    if output.exists() or online_run.exists():raise FileExistsError('refined BC start requires new output and run')
    paths=(actor,learner_path,source_bc_learner)
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    def restore(path):
        d=torch.load(path,map_location='cpu',weights_only=True)
        l=Learner(Config(**d['config']),device='cpu',backbone_path=backbone,synthetic=d['synthetic'])
        l.load(path);return l
    refined=restore(learner_path);original=restore(source_bc_learner)
    validate_policy_pair(refined,torch.load(actor,map_location='cpu',weights_only=True))
    for l in (original,refined):
        if (l.updates or l.actor_updates or l.bc_updates<1 or l.critic_opt.state
                or l.actor_opt.state or l.alpha_opt.state):
            raise ValueError('refined BC start requires zero SAC history and optimizer state')
    if original.execution_restriction or original.offline_actor_updates:
        raise ValueError('original BC source must be unmodified BC')
    meta=refined.candidate_metadata or {};steps=refined.offline_actor_updates
    if (meta.get('method')!='supervised_bc_encoder_actor_augmentation_v1'
            or refined.execution_restriction!='offline_actor_repair'
            or type(steps) is not int or steps<=0
            or meta.get('supervised_correction_steps')!=steps
            or meta.get('offline_encoder_updates')!=steps
            or meta.get('source_bc_updates')!=original.bc_updates
            or refined.bc_updates!=original.bc_updates
            or meta.get('source_sac_updates')!=0 or meta.get('source_actor_updates')!=0
            or meta.get('source_learner_sha256')!=hashes[str(source_bc_learner.resolve())]):
        raise ValueError('refined BC provenance/counts do not match original source')
    if refined.synthetic!=original.synthetic or refined.cfg.fingerprint!=original.cfg.fingerprint:
        raise ValueError('refined BC source contract mismatch')
    if refined.bc_opt.state:raise ValueError('refined BC has stale supervised optimizer state')
    for name in ('critics','target_critics'):
        if state_digest(getattr(refined,name).state_dict())!=state_digest(getattr(original,name).state_dict()):
            raise ValueError('refined BC critic weights differ from original BC')
    if (state_digest(refined.encoder.backbone.state_dict())!=state_digest(original.encoder.backbone.state_dict())
            or not torch.equal(refined.log_alpha,original.log_alpha)
            or state_digest(refined.target_encoder.state_dict())!=state_digest(refined.encoder.state_dict())):
        raise ValueError('refined BC backbone/temperature/target provenance mismatch')
    from .data import load_episode
    records=meta.get('training_episode_hashes');identities=set()
    if not isinstance(records,dict) or not records:raise ValueError('refined BC training provenance missing')
    for path,digest in records.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('refined BC training source changed')
        episode=load_episode(path,refined.cfg)
        if episode.metadata.get('training_excluded'):raise ValueError('evaluation-only source cannot initialize refined BC')
        eid=episode.metadata['episode_id']
        if eid in identities:raise ValueError('duplicate refined BC training episode')
        identities.add(eid)
    cfg=replace(refined.cfg,actor_warmup_updates=1000,actor_learning_rate_scale=.1,
        actor_log_std_max=-2.3,bc_regularization=5.,freeze_encoder=False,
        policy_reference_coefficient=0.,encoder_bc_regularization=0.)
    result=Learner(cfg,device='cpu',backbone_path=backbone,synthetic=refined.synthetic)
    groups=('encoder','actor','critics','target_encoder','target_critics')
    before={n:state_digest(getattr(refined,n).state_dict()) for n in groups}
    for name in groups:getattr(result,name).load_state_dict(getattr(refined,name).state_dict())
    with torch.no_grad():result.log_alpha.copy_(refined.log_alpha)
    result.bc_updates=original.bc_updates+steps
    accounting=dict(original_bc_updates=original.bc_updates,supervised_refinement_updates=steps,
        total_bc_updates=result.bc_updates,source_offline_actor_updates=steps,
        new_offline_actor_updates=0,sac_updates=0,actor_rl_updates=0)
    result.initialization=dict(kind='EXPLICIT_SUPERVISED_BC_ACCOUNTING',source_hashes=hashes,accounting=accounting)
    result.install_bc_reference(coefficient=coefficient,provenance=dict(source_hashes=hashes,
        fresh_online_run=str(online_run.resolve()),accounting=accounting,
        source_candidate_metadata=meta,data_policy='fresh online only; no historical online seeds'))
    assert all(state_digest(getattr(result,n).state_dict())==v for n,v in before.items())
    output.mkdir(parents=True);result.save(output/'learner.pt');save_policy(result,output/'actor.pt')
    (output/'config.json').write_text(json.dumps(dict(schema='omi-a-insertion-config-file-v1',config=asdict(result.cfg)),indent=2)+'\n')
    restored=restore(output/'learner.pt');validate_policy_pair(restored,torch.load(output/'actor.pt',weights_only=True))
    assert all(state_digest(getattr(restored,n).state_dict())==v for n,v in before.items())
    try:Policy.load(output/'actor.pt',for_execution=True,allow_synthetic=refined.synthetic)
    except ValueError as exc:
        if 'protected BC' not in str(exc):raise
    else:raise AssertionError('unqualified refined BC start must not execute')
    sha=hashlib.sha256((output/'actor.pt').read_bytes()).hexdigest()
    report=dict(schema='omi-refined-protected-bc-start-v1',source_hashes=hashes,accounting=accounting,
        modules_exact_refined_bc=True,fresh_optimizers=True,freeze_encoder=True,
        reference_coefficient=coefficient,critic_warmup=1000,execution_qualified=False,
        actor_sha256=sha,online_run=str(online_run.resolve()),online_pool_created=False,
        historical_online_seed_runs=[],training_started=False,robot_connected=False)
    (output/'candidate.json').write_text(json.dumps(report,indent=2)+'\n')
    qualification=dict(schema='omi-a-execution-qualification-v1',contract=result.cfg.fingerprint,
        checkpoint_sha256=sha,checks={k:False for k in REQUIRED_CHECKS},profile_sha256=None,
        timing_profile_sha256=None,allow_protected_bc=False,allow_online_descendants=False,
        operator_motion_authorized=False,physical_button_start_only=True,assistant_start_authorized=False,
        operator_confirmation=None,operator_confirmation_sha256=None)
    (output/'qualification.template.json').write_text(json.dumps(qualification,indent=2)+'\n')
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor',type=Path,required=True)
    parser.add_argument('--learner',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backbone',type=Path,required=True)
    parser.add_argument('--online-run',type=Path,required=True)
    parser.add_argument('--coefficient',type=float,default=20.)
    parser.add_argument('--source-bc-learner',type=Path,help='explicit original BC source for audited supervised-refinement accounting')
    args=parser.parse_args(argv)
    if args.source_bc_learner:
        report=prepare_refined_bc_start(args.actor,args.learner,args.source_bc_learner,args.output,
            backbone=args.backbone,online_run=args.online_run,coefficient=args.coefficient)
    else:report=prepare_bc_start(args.actor,args.learner,args.output,backbone=args.backbone,
        online_run=args.online_run,coefficient=args.coefficient)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
