"""Immutable per-version policy archives and stopped-run learner snapshots.

Archives support fixed inference and value analysis. They are not replay-buffer
backups and cannot be used directly as mutable online training directories.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import uuid

import torch

from .exchange import atomic_json, atomic_torch, owner_lock, sync_directory
from .networks import VERSION

MARKER = 'checkpoint_archive.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def same_weights(left, right):
    return left.keys() == right.keys() and all(
        torch.equal(value.detach().cpu(), right[key].detach().cpu()) for key, value in left.items())


def _identity(left, right):
    return all(left[k] == right[k] for k in ('version', 'recipe', 'contract', 'updates'))


def archive_checkpoint(run, actor_state, *, learner_state=None, reason, details=None, model_version=VERSION):
    """Never overwrite a policy. An identical archive may gain learner state."""
    run = Path(run).resolve()
    if actor_state['version'] != model_version or type(actor_state['updates']) is not int or actor_state['updates'] < 0:
        raise ValueError('invalid actor checkpoint identity')
    if any(not torch.isfinite(t).all() for t in actor_state['actor'].values()
           if torch.is_floating_point(t)):
        raise ValueError('nonfinite archive weights')
    if learner_state is not None and (not _identity(actor_state, learner_state)
            or not same_weights(actor_state['actor'], learner_state['actor'])):
        raise ValueError('archive actor/learner mismatch')
    root = run/'checkpoints'
    destination = root/f'update_{actor_state["updates"]:09d}'
    with owner_lock(root, 'archive'):
        exists = destination.exists()
        if exists:
            metadata = json.loads((destination/MARKER).read_text())
            for name, expected in metadata['files'].items():
                if digest(destination/name) != expected:
                    raise ValueError('archived file changed: '+name)
            saved = torch.load(destination/'actor.pt', map_location='cpu', weights_only=True)
            if not _identity(saved, actor_state) or not same_weights(saved['actor'], actor_state['actor']):
                raise ValueError('different weights already archived for this version')
            work = destination
        else:
            work = root/('.'+destination.name+'.'+uuid.uuid4().hex+'.tmp')
            work.mkdir()
            atomic_torch(work/'actor.pt', actor_state)
            atomic_json(work/'recipe.json', actor_state['recipe'])
            atomic_json(work/'config.json', actor_state['contract']['config'])
            session_path = run/'async_session.json'
            original_session = json.loads(session_path.read_text()) if session_path.exists() else {}
            atomic_json(work/'async_session.json', dict(mode='async_hil_v1',
                contract=actor_state['contract'],
                control_mode=original_session.get('control_mode', 'periodic_training_v1'),
                archive_only=True))
            metadata = dict(schema='omi-checkpoint-archive-v1', source_run=str(run),
                updates=actor_state['updates'], created_local=datetime.now().astimezone().isoformat(),
                contains_replay=False, policy_immutable=True, reasons=[], observations=[], files={})
        if learner_state is not None and not (work/'learner.pt').exists():
            atomic_torch(work/'learner.pt', learner_state)
        elif learner_state is not None:
            previous = torch.load(work/'learner.pt', map_location='cpu', weights_only=True)
            if (not _identity(previous, learner_state)
                    or previous['hyperparameters'] != learner_state['hyperparameters']
                    or any(not same_weights(previous[k], learner_state[k]) for k in ('actor','critic','target'))
                    or not torch.equal(previous['temperature_raw'].cpu(), learner_state['temperature_raw'].cpu())):
                raise ValueError('different learner weights already archived for this version')
        if reason not in metadata['reasons']:
            metadata['reasons'].append(reason)
            metadata['observations'].append(dict(reason=reason,
                recorded_local=datetime.now().astimezone().isoformat(), details=details or {}))
        metadata['has_learner'] = (work/'learner.pt').exists()
        metadata['files'] = {name: digest(work/name) for name in (
            'actor.pt','config.json','recipe.json','async_session.json','learner.pt') if (work/name).exists()}
        atomic_json(work/MARKER, metadata)
        if not exists:
            work.rename(destination)
            sync_directory(root)
    return destination


def archive_loaded_policy(run, actor, version, recipe, contract, *, complete_episodes=None, model_version=VERSION):
    # Serialize the object actually loaded by Actor, not run/actor.pt, which the
    # learner may have replaced with a newer policy while load/probe was running.
    state = dict(version=model_version, recipe=recipe, contract=contract, updates=version,
                 actor={k: v.detach().cpu().clone() for k,v in actor.state_dict().items()})
    return archive_checkpoint(run, state, reason='actor_loaded', model_version=model_version,
                              details=dict(complete_episodes=complete_episodes))


def archive_learner(run, agent):
    state = agent.checkpoint()
    actor = {k: state[k] for k in ('version','recipe','contract','updates','actor')}
    return archive_checkpoint(run, actor, learner_state=state, reason='learner_shutdown',
                              model_version=getattr(agent, 'model_version', VERSION))


def archive_stopped_run(run):
    run = Path(run).resolve()
    if (run/MARKER).exists():
        raise ValueError('source is already an immutable checkpoint archive')
    with owner_lock(run, 'actor'), owner_lock(run, 'learner'):
        actor = torch.load(run/'actor.pt', map_location='cpu', weights_only=True)
        learner = torch.load(run/'learner.pt', map_location='cpu', weights_only=True)
        result = archive_checkpoint(run, actor, learner_state=learner,
                                    reason='manual_stopped_snapshot')
        assert same_weights(torch.load(result/'actor.pt',map_location='cpu',weights_only=True)['actor'],actor['actor'])
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    print('ARCHIVED: '+str(archive_stopped_run(args.run)), flush=True)


if __name__ == '__main__':
    main()
