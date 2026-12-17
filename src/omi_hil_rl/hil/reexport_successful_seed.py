"""Versioned RL seed from BC training originals, preserving source bytes.

Success comes from the original audit/button event. A terminal observation is
selected only from actually recorded post-stop observations and EEF feedback.
No reward is moved back across a gap, and validation originals stay excluded.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .config import HILConfig
from .exchange import atomic_json, owner_lock, read_episode
from .observation_storage import FrameWriter, ObservationReader
from .periodic_bc_label import validate_bc_label
from .periodic_replay import convert
from omi_hil_rl.training.eef_bc_data import sha256


def post_success_boundary(directory, ticks, audit):
    reader = ObservationReader()
    metadata, observation = reader.read(directory/'boundary.npz')
    stop = metadata.get('terminal_success_stop_ns', metadata.get('terminal_stop_ns'))
    if audit.get('success') is not True or audit.get('reason') != 'success' or not isinstance(stop, int):
        raise ValueError('explicit original success audit and recorded stop time required')
    metadata['terminal_success_stop_ns'] = stop
    metadata['terminal_stop_ns'] = stop
    epoch = ticks[-1].get('control_epoch', 0)
    if (metadata.get('control_epoch', 0) == epoch and
            metadata['observation_reference_ns'] >= stop and
            (metadata.get('eef_receive_ns') or -1) >= stop):
        return (metadata, observation), 'original_boundary'
    # Older collection could retain a pre-stop boundary even while recording
    # later observations during the existing 300ms drain. Read those records.
    for path in sorted((directory/'observations').glob('*.npz')):
        status, obs = reader.read(path)
        stamp = status.get('observation_reference_ns', status.get('reference_ns', -1))
        eef = (status.get('source_receive_ns') or {}).get('eef') or -1
        candidate_epoch = status.get('control_epoch', status.get('epoch', 0))
        if (obs and stop <= stamp <= stop+300_000_000 and
                stop <= eef <= stamp and candidate_epoch == epoch and
                stamp > ticks[-1]['observation_reference_ns']):
            return (dict(metadata, observation_reference_ns=stamp, eef_receive_ns=eef,
                         control_epoch=epoch, boundary_observation_source=str(path.name),
                         boundary_provenance='recorded_post_stop_observation'), obs), str(path.relative_to(directory))
    raise ValueError('no recorded post-success observation/EEF: '+directory.name)


def reexport(source, bc_run, output):
    source, bc_run, output = map(lambda p: Path(p).resolve(), (source, bc_run, output))
    if output.exists() or any(output == p or p in output.parents or output in p.parents for p in (source, bc_run)):
        raise ValueError('use a new output outside the source and BC directories')
    with owner_lock(source, 'actor'), owner_lock(bc_run, 'actor'):
        index = json.loads((bc_run/'dataset.json').read_text())
        training = {e['source_episode'] for e in index['episodes'] if e['split'] == 'training'}
        validation = {e['source_episode'] for e in index['episodes'] if e['split'] == 'validation'}
        if not training or training & validation or index.get('selection_policy') != 'successful_original_episodes_only':
            raise ValueError('successful, original-episode-disjoint BC index required')
        for entry in index['episodes']:
            if entry['split'] != 'training':
                continue
            directory = Path(entry['path'])
            if sha256(directory/'ready.json') != entry['manifest_sha256']:
                raise ValueError('original BC training manifest changed')
            for step, digest in enumerate(entry['sample_sha256']):
                if sha256(directory/f'{step:06d}.npz') != digest:
                    raise ValueError('original BC training sample changed')
        session = json.loads((source/'session.json').read_text())
        config = HILConfig(**session['config'])
        if config.replay_contract() != session['contract']:
            raise ValueError('source contract mismatch')
        bc_config = HILConfig(**json.loads((bc_run/'config.json').read_text()))
        if bc_config.replay_contract() != session['contract']:
            raise ValueError('BC/source contract mismatch')
        originals = {}
        for ident in sorted(training):
            directory = source/'periodic_episodes'/ident
            audit = json.loads((directory/'audit.json').read_text())
            if audit.get('success') is not True or not audit.get('training_ready'):
                raise ValueError('training original is not a usable success: '+ident)
            for p in directory.rglob('*'):
                if p.is_file():
                    originals[str(p.relative_to(source))] = sha256(p)
        source_index_hash = sha256(bc_run/'dataset.json')
        actor_hash = sha256(bc_run/'actor.pt')
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output/'session.json', dict(session, derived_from=str(source),
            purpose='RL seed from BC training originals only; original files unchanged'))
        episodes = []
        summaries = []
        for ident in sorted(training):
            original = source/'periodic_episodes'/ident
            directory = output/'periodic_episodes'/ident
            shutil.copytree(original, directory)
            audit = json.loads((directory/'audit.json').read_text())
            atomic_json(directory/'source_audit.json', audit)
            ticks = []
            for path in sorted(directory.glob('[0-9]*.npz')):
                with np.load(path, allow_pickle=False) as archive:
                    ticks.append(json.loads(str(archive['metadata'])))
            if len(ticks) != audit['ticks']:
                raise ValueError('incomplete original ticks: '+ident)
            boundary, boundary_source = post_success_boundary(directory, ticks, audit)
            receipts = [json.loads(line) for line in (directory/'receipts.jsonl').read_text().splitlines() if line]
            interruptions = json.loads((directory/'interruptions.json').read_text())
            writer = FrameWriter(directory/'rl_terminal_v2_frames')
            writer.write(directory/'boundary.npz', boundary[0], boundary[1])
            result = convert(directory, output, session['contract'], audit.get('policy_version', 0),
                ticks, receipts, interruptions, boundary, audit,
                timing_policy=audit['timing_policy'], frame_writer=writer)
            if not result.get('success_label_recorded'):
                raise ValueError('terminal success still not eligible: '+ident)
            atomic_json(directory/'audit.json', dict(audit, **result,
                derived_terminal_policy='explicit_success_short_command_v1',
                original_audit_sha256=originals[str((original/'audit.json').relative_to(source))],
                boundary_source=boundary_source))
            rewards = 0
            for name in result['segments']:
                path = output/'episodes'/name
                manifest = json.loads((path/'ready.json').read_text())
                sample_hashes = []
                for record in read_episode(path, manifest):
                    validate_bc_label(session['contract'], record['executed_action'], record)
                    if record['action_source'] != 'human':
                        raise ValueError('nonhuman seed action')
                    rewards += int(record['reward'] == 1. and record['terminated'])
                    sample_hashes.append(sha256(path/f"{record['step']:06d}.npz"))
                episodes.append(dict(path=str(path), manifest=manifest,
                    manifest_sha256=sha256(path/'ready.json'), sample_sha256=sample_hashes,
                    source_episode=ident, original_episode_success=True, split='training'))
            if rewards != 1:
                raise ValueError('expected exactly one explicit terminal reward per successful original')
            summaries.append(dict(episode=ident, original_transitions=audit['transitions'],
                                  transitions=result['transitions'], positive_terminal_rewards=rewards,
                                  boundary_source=boundary_source))
        unchanged = all(sha256(source/name) == digest for name, digest in originals.items())
        if not unchanged or sha256(bc_run/'actor.pt') != actor_hash or sha256(bc_run/'dataset.json') != source_index_hash:
            raise ValueError('source artifacts changed during re-export')
        atomic_json(output/'dataset.json', dict(episodes=episodes, sources=[str(source)],
            purpose='RL seed only; does not replace the BC training dataset',
            selection_policy='successful_bc_training_originals_terminal_v2',
            source_bc_index=str(bc_run/'dataset.json'), source_bc_index_sha256=source_index_hash,
            source_bc_actor_sha256=actor_hash, selected_source_episodes=sorted(training),
            excluded_validation_originals=sorted(validation)))
        report = dict(source=str(source), bc_run=str(bc_run), originals_unchanged=unchanged,
            source_bc_actor_sha256=actor_hash, source_files_sha256=originals,
            source_episodes=len(training), excluded_validation_originals=sorted(validation),
            transitions=sum(e['manifest']['count'] for e in episodes),
            positive_terminal_rewards=sum(row['positive_terminal_rewards'] for row in summaries),
            episodes=summaries, robot_publishers_created=0, learner_started=False)
        atomic_json(output/'reexport_report.json', report)
        return {k: v for k, v in report.items() if k != 'source_files_sha256'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--bc-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reexport(args.source, args.bc_run, args.output), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
