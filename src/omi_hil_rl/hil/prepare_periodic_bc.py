"""Build a read-only, BC-specific index from periodic human ready segments."""
import argparse
import json
from pathlib import Path
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np

from .exchange import atomic_json, read_episode
from .periodic_bc_label import validate_bc_label
from omi_hil_rl.training.eef_bc_data import sha256
from omi_hil_rl.training.transition_replay import TransitionReplay, _spaces


def prepare(source, output, *, seed=7, success_only=False, pretrained=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('use a new output directory')
    pretrained_sha256 = sha256(pretrained) if pretrained is not None else None
    session = json.loads((source/'session.json').read_text())
    if session.get('mode') != 'human_rl_periodic_v1':
        raise ValueError('source is not a periodic human collection session')
    contract = session['contract']
    audits = {p.parent.name: json.loads(p.read_text())
              for p in source.glob('periodic_episodes/*/audit.json')}
    paths = sorted(source.glob('episodes/*/ready.json'))
    if not paths:
        raise ValueError('no ready human segments')
    groups = {p.parent.name.rsplit('-segment-', 1)[0] for p in paths}
    if len(groups) < 2 or not groups <= audits.keys():
        raise ValueError('need two or more audited source episodes for a held-out split')
    all_groups = set(groups)
    if success_only:
        groups = {name for name in groups if audits[name].get('success') is True}
        paths = [p for p in paths if p.parent.name.rsplit('-segment-', 1)[0] in groups]
        if len(groups) < 2:
            raise ValueError('need two or more successful original episodes for a held-out split')
    successes = sorted(name for name in groups if audits[name]['success'])
    candidates = successes if successes else sorted(groups)
    held = set(random.Random(seed).sample(candidates, min(2, len(candidates), len(groups)-1)))
    observation_space, action_space = _spaces(contract)
    validator = TransitionReplay.__new__(TransitionReplay)
    validator.contract = contract
    validator.buffer = SimpleNamespace(observation_space=observation_space, action_space=action_space)
    entries = []
    sums = dict(tactile=np.zeros(10), state=np.zeros(14))
    squares = {key: np.zeros_like(value) for key, value in sums.items()}
    counts = Counter()
    for ready in paths:
        directory = ready.parent
        source_episode = directory.name.rsplit('-segment-', 1)[0]
        audit = audits[source_episode]
        manifest = json.loads(ready.read_text())
        if (not audit['training_ready'] or directory.name not in audit['segments'] or
                manifest['contract'] != contract or not manifest['keep'] or
                manifest['count'] < 1 or len(list(directory.glob('*.npz'))) != manifest['count']):
            raise ValueError('unready or incomplete periodic segment: '+str(directory))
        hashes = []
        for record in read_episode(directory, manifest):
            validator.validate(record, origin=manifest['origin'])
            if record['action_source'] != 'human':
                raise ValueError('BC source contains a policy action')
            validate_bc_label(contract, record['executed_action'], record)
            for observation in (record['observation'], record['next_observation']):
                if record['command_audit'].get('timing_policy') == 'diagnostic_only_v1':
                    continue  # Fixed-shape masked history was already validated above.
                if not observation['history_mask'].all() or not np.all(observation['camera_mask']):
                    raise ValueError('BC source has incomplete observation history')
            hashes.append(sha256(directory/f"{record['step']:06d}.npz"))
            if pretrained is not None and source_episode not in held:
                observation = record['observation']
                valid = observation['history_mask'].astype(bool)
                values = dict(
                    tactile=observation['tactile'][valid].astype(np.float64).transpose(0, 2, 3, 1).reshape(-1, 10),
                    state=observation['state'][valid].astype(np.float64).reshape(-1, 14))
                for key, value in values.items():
                    sums[key] += value.sum(0)
                    squares[key] += np.square(value).sum(0)
                    counts[key] += len(value)
        entries.append(dict(path=str(directory), manifest=manifest,
            manifest_sha256=sha256(ready), sample_sha256=hashes,
            source_episode=source_episode,
            original_episode_success=bool(audit['success']),
            source_audit_sha256=sha256(source/'periodic_episodes'/source_episode/'audit.json'),
            split='validation' if source_episode in held else 'training'))
        print(f"BC_INDEX {entries[-1]['split']}: {directory.name} ({manifest['count']})", flush=True)
    recipe = None
    if pretrained is not None:
        from .config import HILConfig
        from omi_hil_rl.training.eef_bc_grid import GridProfile
        config = HILConfig(**contract['config'])
        if config.replay_contract() != contract:
            raise ValueError('source config/contract mismatch')
        normalization = {}
        for key, floor, shape in [('tactile', 1e-4, (1, 10, 1, 1)), ('state', 1e-3, (1, 14))]:
            if not counts[key]:
                raise ValueError('no valid training history for normalization')
            mean = sums[key]/counts[key]
            std = np.maximum(np.sqrt(np.maximum(squares[key]/counts[key]-mean**2, 0)), floor)
            if key == 'state':
                mean[:7], std[:7] = 0, 1
            normalization[key+'_mean'] = mean.reshape(shape).tolist()
            normalization[key+'_std'] = std.reshape(shape).tolist()
        recipe = dict(encoder='current9stack', base_contract=GridProfile(config.wrist_camera).CONTRACT,
            normalization=normalization, sdk_convention=config.sdk_convention, wrench_history=False,
            control_head_initialization='scratch',
            normalization_source='training_original_episodes_valid_history_only',
            pretrained_sha256=pretrained_sha256)
    output.mkdir(parents=True)
    atomic_json(output/'dataset.json', dict(sources=[str(source)], seed=seed, episodes=entries,
        source_session_sha256=sha256(source/'session.json'),
        split_basis='original_periodic_episode',
        selection_policy='successful_original_episodes_only' if success_only else 'all_ready_original_episodes',
        selected_source_episodes=sorted(groups), excluded_source_episodes=sorted(all_groups-groups),
        outcome_verification='operator_button_not_independent_visual_confirmation'))
    if recipe is not None:
        atomic_json(output/'recipe.json', recipe)
        atomic_json(output/'config.json', contract['config'])
    return dict(segments=len(entries), source_episodes=len(groups),
                samples=sum(e['manifest']['count'] for e in entries), held_out_source_episodes=sorted(held))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--success-only', action='store_true',
                        help='select every valid segment from successful ORIGINAL episodes, not only terminal segments')
    parser.add_argument('--pretrained', type=Path,
                        help='also prepare a fresh BC recipe; normalization uses only training episodes/valid history')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, seed=args.seed,
                             success_only=args.success_only, pretrained=args.pretrained)), flush=True)


if __name__ == '__main__':
    main()
