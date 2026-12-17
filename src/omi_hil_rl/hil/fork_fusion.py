"""Fork a stopped cached-replay RL run and enable its shared fusion layer.

Preserve learned weights, counters, RNG and existing Adam moments. Only newly
unfrozen parameters start with empty optimizer state. This never starts ROS.
"""
import argparse
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace
import uuid

import torch

from .config import HILConfig
from .exchange import atomic_json, atomic_torch, owner_lock, sync_directory
from .networks import SAC, VERSION
from .run_settings import verify_session_settings


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def migrate_checkpoint(state):
    """Return an independent checkpoint with named Adam-state migration."""
    hyper = state['hyperparameters']
    if (state['version'] != VERSION or state['recipe']['encoder'] != 'current9stack'
            or not hyper.get('freeze_encoder') or not hyper.get('train_tactile_encoder')
            or hyper.get('train_fusion_layer')):
        raise ValueError('expected frozen fusion with trainable tactile current9stack encoder')
    if state['updates'] < hyper['critic_warmup_updates']:
        raise ValueError('finish the existing critic warmup before this experiment')
    # restore validates shared encoder copies and the original optimizer layout.
    old = SAC.restore(state, device='cpu', expected_contract=state['contract'])
    result = deepcopy(state)
    result['hyperparameters']['train_fusion_layer'] = True
    fresh = SAC(state['recipe'], state['contract'], device='cpu',
                **result['hyperparameters'])
    old_names = {id(p): name for name, p in old.critic.named_parameters()}
    new_names = {id(p): name for name, p in fresh.critic.named_parameters()}
    old_serial = old.critic_optimizer.state_dict()
    new_serial = fresh.critic_optimizer.state_dict()
    if len(old_serial['param_groups']) != len(new_serial['param_groups']):
        raise ValueError('unexpected critic optimizer groups')
    old_ids = {}
    for live, saved in zip(old.critic_optimizer.param_groups, old_serial['param_groups']):
        for parameter, ident in zip(live['params'], saved['params']):
            old_ids[old_names[id(parameter)]] = ident
    added, preserved = [], []
    for live, saved, previous in zip(fresh.critic_optimizer.param_groups,
                                     new_serial['param_groups'], old_serial['param_groups']):
        # Preserve group options, including any previously saved learning rates.
        saved.update({k: deepcopy(v) for k, v in previous.items() if k != 'params'})
        for parameter, ident in zip(live['params'], saved['params']):
            name = new_names[id(parameter)]
            if name in old_ids:
                previous_id = old_ids[name]
                if previous_id in old_serial['state']:
                    new_serial['state'][ident] = deepcopy(old_serial['state'][previous_id])
                preserved.append(name)
            else:
                added.append(name)
    expected = [name for name, _ in fresh.critic.named_parameters()
                if name.startswith('encoder.model.head.')]
    if sorted(added) != sorted(expected) or set(preserved) != set(old_ids):
        raise ValueError('migration must add only fusion parameters and retain all old parameters')
    result['critic_optimizer'] = new_serial
    # Exercise the normal resume path before accepting the new checkpoint.
    restored = SAC.restore(result, device='cpu', expected_contract=state['contract'])
    if not all(p.requires_grad for p in restored.actor.encoder.model.head.parameters()):
        raise ValueError('fusion did not unfreeze on resume')
    return result, dict(added_parameters=added, preserved_parameters=preserved,
                        preserved_adam_states=len(old_serial['state']),
                        new_adam_states_initially_empty=True)


def _inventory(root):
    """Hash durable source files, excluding transient locks and telemetry."""
    result = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if relative.parts[0] == 'monitor' or path.name.endswith(('.lock', '.tmp')):
            continue
        if path.is_symlink():
            raise ValueError('symlink in source run: ' + str(relative))
        if path.is_file():
            result[str(relative)] = digest(path)
    return result


def _catalog_counts(connection):
    return [list(row) for row in connection.execute(
        'SELECT seed, COUNT(*), SUM(human) FROM records GROUP BY seed ORDER BY seed')]


def _copy_catalog(source, destination):
    """Copy the locked DB/WAL before opening SQLite; never alter source SHM."""
    origin = source / 'replay'
    target = destination / 'replay'
    for name in ('catalog.sqlite3', 'catalog.sqlite3-wal'):
        if (origin/name).exists():
            shutil.copy2(origin/name, target/name)
            if digest(origin/name) != digest(target/name):
                raise ValueError('copied SQLite snapshot hash mismatch')
    with closing(sqlite3.connect(target / 'catalog.sqlite3')) as new:
        if new.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
            raise ValueError('copied replay catalog failed integrity check')
        expected = _catalog_counts(new)
        with new:
            for table, column in [('sources', 'path'), ('records', 'path'),
                                  ('records', 'next_path')]:
                for rowid, value in new.execute(
                        f'SELECT rowid, {column} FROM {table} WHERE {column} IS NOT NULL').fetchall():
                    path = Path(value)
                    if path.is_absolute() and path.is_relative_to(source):
                        replacement = os.path.relpath(path, origin)
                        new.execute(f'UPDATE {table} SET {column}=? WHERE rowid=?',
                                    (replacement, rowid))
            if _catalog_counts(new) != expected:
                raise ValueError('replay counts changed during fork')
            for table, column in [('sources', 'path'), ('records', 'path'),
                                  ('records', 'next_path')]:
                for (value,) in new.execute(
                        f'SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL'):
                    if not (target / value).is_file():
                        raise ValueError('missing copied replay file: ' + value)
            if new.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                raise ValueError('fork replay catalog failed integrity check')
    return expected


def fork_run(source, destination, settings, settings_output):
    source, destination, settings, settings_output = (
        Path(p).resolve() for p in (source, destination, settings, settings_output))
    if (not source.is_dir() or source == destination or source in destination.parents
            or destination in source.parents or destination.exists() or settings_output.exists()
            or source == settings_output or source in settings_output.parents
            or destination == settings_output or destination in settings_output.parents):
        raise ValueError('use a stopped source and new, separate run/settings destinations')
    document = json.loads(settings.read_text())
    from .run_settings import ROOT
    if any((ROOT / document[section]['run']).resolve() != source
           for section in ('prepare', 'online')):
        raise ValueError('source settings must select the source run in both sections')
    with owner_lock(source, 'actor'), owner_lock(source, 'learner'), owner_lock(source/'replay', 'writer'):
        verify_session_settings(SimpleNamespace(run=source, _settings_document=document))
        manifest = json.loads((source/'replay/manifest.json').read_text())
        if manifest.get('backend') != 'omi-cached-dual-replay-v1' or not manifest.get('clean'):
            raise ValueError('expected a clean cached replay after graceful shutdown')
        state = torch.load(source/'learner.pt', map_location='cpu', weights_only=True)
        actor = torch.load(source/'actor.pt', map_location='cpu', weights_only=True)
        config = HILConfig(**json.loads((source/'config.json').read_text()))
        if any(state[k] != actor[k] for k in ('version', 'contract', 'recipe', 'updates')):
            raise ValueError('source actor/learner mismatch')
        if state['contract'] != config.replay_contract() or any(
                not torch.equal(v, state['actor'][k]) for k, v in actor['actor'].items()):
            raise ValueError('source actor weights or contract mismatch')
        migrated, optimizer_report = migrate_checkpoint(state)
        before = _inventory(source)
        required = sum((source/p).stat().st_size for p in before)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination.parent).free < required + 2_000_000_000:
            raise RuntimeError('insufficient space for independent copy')
        staging = destination.with_name('.' + destination.name + '.' + uuid.uuid4().hex + '.staging')
        staging.mkdir()
        # Failed staging directories remain inspectable and cannot be launched by
        # the final settings file; never delete or overwrite the original run.
        for relative in before:
            if relative.startswith('replay/catalog.sqlite3'):
                continue
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source/relative, target)
            if digest(target) != before[relative]:
                raise ValueError('copied file hash mismatch: ' + relative)
        counts = _copy_catalog(source, staging)
        # Retain historical provenance, but do not present old process status or
        # old flags as this experiment's live state.
        history = staging/'fork_history'
        history.mkdir(exist_ok=True)
        for name in ('status.json', 'async_state.json', 'settings_online.json',
                     'settings_prepare.json', 'initialization_verification.json'):
            if (staging/name).exists():
                (staging/name).rename(history/name)
        init = json.loads((staging/'bc_initialization.json').read_text())
        atomic_json(history/'bc_initialization.json', init)
        init.update(train_fusion_layer=True, fusion_layer_frozen=False,
                    fork_source=str(source), fork_updates=state['updates'])
        atomic_json(staging/'bc_initialization.json', init)
        atomic_torch(staging/'learner.pt', migrated)
        new_document = deepcopy(document)
        new_document['description'] = 'Fusion-unfrozen continuation of ' + str(source)
        for section in ('prepare', 'online'):
            new_document[section]['run'] = str(destination)
        new_document['prepare']['train_fusion_layer'] = True
        atomic_json(staging/'experiment_settings.json', new_document)
        verify_session_settings(SimpleNamespace(run=staging, _settings_document=new_document))
        if _inventory(source) != before:
            raise ValueError('source files changed during fork')
        report = dict(schema='omi-fusion-fork-v1', source=str(source), run=str(destination),
                      source_updates=state['updates'], fusion_learning_rate=state['hyperparameters']['encoder_learning_rate'],
                      optimizer=optimizer_report, replay_counts=counts,
                      source_files_verified=len(before), source_unchanged=True,
                      weights_unchanged=True, update_counter_unchanged=True,
                      visual_frozen=True, tactile_trainable=True, fusion_trainable=True,
                      settings_output=str(settings_output))
        atomic_json(staging/'fusion_fork.json', report)
        # Full file fingerprints allow later verification of the original run.
        atomic_json(staging/'source_file_hashes.json', before)
        staging.rename(destination)
        sync_directory(destination.parent)
        settings_output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(settings_output, new_document)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--parameter', type=Path, required=True)
    parser.add_argument('--settings-output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(fork_run(args.source, args.run, args.parameter, args.settings_output),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
