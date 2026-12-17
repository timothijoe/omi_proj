"""Fixed checkpoint evaluation using the existing periodic robot control path.

The source run must be stopped. Both source writer locks stay held throughout
evaluation; all observations and commands are audited in a separate directory.
This module never constructs a Learner or opens a training replay.
"""
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import signal
import time

import torch

from .async_training import AsyncActor
from .alternating import make_transport
from .config import HILConfig
from .exchange import atomic_json, owner_lock
from .networks import VERSION
from .periodic_control import run_periodic
from .telemetry import TelemetryWriter


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def bc_source_session(source):
    """Read a BC-only source for fixed inference, without preparing SAC state."""
    source = Path(source)
    state = torch.load(source/'actor.pt', map_location='cpu', weights_only=True)
    config = HILConfig(**json.loads((source/'config.json').read_text()))
    if (state.get('version') != VERSION or state.get('training_method') != 'behavior_cloning' or
            state['contract'] != config.replay_contract()):
        raise ValueError('a matching BC checkpoint is required when no async session exists')
    return dict(mode='fixed_bc_source_v1', contract=state['contract'],
                control_mode='periodic_training_v1')


def prepare_evaluation(source, output, config):
    """Caller holds source actor/learner locks. Only writes a new output tree."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('evaluation output must be outside the source training run')
    if output.exists():
        raise ValueError('evaluation output already exists; choose a NEW directory')
    state = torch.load(source/'actor.pt', map_location='cpu', weights_only=True)
    if state.get('version') != VERSION or state['contract'] != config.replay_contract():
        raise ValueError('source checkpoint/config contract mismatch')
    recipe = json.loads((source/'recipe.json').read_text())
    if state['recipe'] != recipe:
        raise ValueError('source checkpoint/recipe mismatch')
    if any(not torch.isfinite(v).all() for v in state['actor'].values()
           if torch.is_floating_point(v)):
        raise ValueError('source actor has nonfinite parameters')
    version = state['updates']
    training_method = state.get('training_method', 'rl_actor')
    del state
    output.mkdir(parents=True, exist_ok=False)
    for name in ('actor.pt', 'config.json', 'recipe.json'):
        shutil.copy2(source/name, output/name)
    # This is explicitly numerical warmup, never a fabricated demonstration.
    atomic_json(output/'dataset.json', dict(episodes=[], training_data_policy='new_session_only',
        note='Numerical warmup only; evaluation observations are audit-only, not training data.'))
    manifest = dict(schema='omi-fixed-policy-evaluation-v1', source_run=str(source),
        source_checkpoint=str(source/'actor.pt'), policy_version=version,
        source_training_method=training_method,
        created_local=datetime.now().astimezone().isoformat(),
        learner_enabled=False, replay_writes=False, deterministic=True,
        exploration_noise_std=0., policy_selection='fixed_checkpoint_at_start',
        contract=config.replay_contract(),
        files={name: sha256(output/name) for name in ('actor.pt', 'config.json', 'recipe.json')})
    if manifest['files']['actor.pt'] != sha256(source/'actor.pt'):
        raise ValueError('source checkpoint changed during snapshot')
    atomic_json(output/'evaluation_session.json', manifest)
    return manifest


def validate_evaluation(output):
    output = Path(output)
    session = json.loads((output/'evaluation_session.json').read_text())
    config = HILConfig(**json.loads((output/'config.json').read_text()))
    if (session.get('schema') != 'omi-fixed-policy-evaluation-v1' or
            session.get('learner_enabled') is not False or session.get('replay_writes') is not False or
            session.get('deterministic') is not True or session.get('exploration_noise_std') != 0. or
            session['contract'] != config.replay_contract()):
        raise ValueError('invalid fixed evaluation session')
    for name in ('actor.pt', 'config.json', 'recipe.json'):
        if sha256(output/name) != session['files'][name]:
            raise ValueError('fixed evaluation file changed: '+name)
    if any((output/name).exists() for name in ('learner.pt', 'async_session.json', 'replay', 'episodes')):
        raise ValueError('cannot mix fixed evaluation with training state')
    return session


class FixedEvaluationActor(AsyncActor):
    # The entire evaluation directory already holds a fixed policy snapshot.
    archive_loaded_checkpoints = False

    def state(self, phase, **details):
        if phase == 'EPISODE_RECORDED':
            self.completed += 1
        value = dict(phase=phase, stage='POLICY_EVAL', policy_version=self.version,
            complete_episodes=self.completed, learner_enabled=False, replay_writes=False,
            deterministic=True, policy_enabled=self.policy,
            policy_selection='fixed_checkpoint_at_start',
            exploration=self.exploration.config(), **details)
        atomic_json(self.run/'async_state.json', value)
        monitor = getattr(self, 'telemetry', None)
        if monitor is not None:
            monitor.update(**value)
            monitor.event('actor_phase', phase=phase, policy_version=self.version,
                          episode=details.get('episode'))
        print(json.dumps(value, ensure_ascii=False), flush=True)
        if phase == 'WAIT_START':
            print('FIXED_EVAL: 等待 Start(315)；RB接管，308成功，307结束；不训练、不入池。', flush=True)

    def load(self, expected=None):
        session = validate_evaluation(self.run)
        if self.actor is not None:
            raise RuntimeError('fixed evaluation cannot reload weights')
        super().load(expected)
        if self.version != session['policy_version']:
            raise ValueError('fixed checkpoint version mismatch')

    def finished(self, result):
        raise RuntimeError('training callback must never run during fixed evaluation')

    def run_episodes(self, episodes):
        return run_periodic(self, episodes, training=False)


def run_evaluation(args, config, source_session):
    if source_session.get('control_mode') != 'periodic_training_v1':
        raise ValueError('fixed evaluation requires a periodic source session')
    source = args.run.resolve()
    output = (args.evaluation_output or
        Path('local/policy_evaluations')/datetime.now().strftime('eval_%Y%m%d_%H%M%S_%f')).resolve()
    # Fail before creating publishers or output if original training is active.
    with ExitStack() as locks:
        locks.enter_context(owner_lock(source, 'actor'))
        locks.enter_context(owner_lock(source, 'learner'))
        manifest = prepare_evaluation(source, output, config)
        locks.enter_context(owner_lock(output, 'actor'))
        effective = dict(getattr(args, '_settings_effective', {}),
            source_run=str(source), run=str(output), inference_only=True,
            exploration_noise_std=0., learner_enabled=False, replay_writes=False)
        atomic_json(output/'settings_evaluation.json', dict(effective=effective,
            source_settings=getattr(args, '_settings_document', None)))
        (output/'episode_notes.csv').write_text(
            'episode_id,operator,result,assistance_reason,failure_stage,start_or_grip_change,video,notes\n',
            encoding='utf-8')
        args.run = output
        args.exploration_noise_std = 0.
        interrupted = False
        def interrupt(signum, frame):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                raise KeyboardInterrupt
        handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        actor = transport = None
        failed = None
        try:
            with TelemetryWriter(output, 'actor') as telemetry:
                telemetry.update(learner_enabled=False, replay_writes=False, deterministic=True,
                                 execute=bool(args.execute), source_run=str(source))
                transport = make_transport(config, json.loads((output/'recipe.json').read_text()), args)
                transport.arbitration_mode = args.arbitration_mode
                actor = FixedEvaluationActor(output, config, transport,
                    device=args.actor_device, policy=True, exploration_noise_std=0.)
                actor.telemetry = transport.telemetry = telemetry
                print('FIXED_POLICY_EVAL: learner=OFF; replay=OFF; exploration=OFF; '
                      f"checkpoint={manifest['policy_version']}; output={output}", flush=True)
                print('评估回合与备注表保存在上述独立目录；原训练目录仅作模型来源。', flush=True)
                try:
                    actor.run_episodes(args.episodes)
                except KeyboardInterrupt:
                    print('STOP_REQUESTED: stopping fixed policy and draining audit writer...', flush=True)
                except Exception as exc:
                    failed = str(exc)
                    transport.stop()
                    actor.close_pipeline()
                    actor.state('PAUSED', reason=failed)
                    transport.reset_requires_release = True
                    print('PAUSED: RB人工复位仍可用；Ctrl+C退出；没有Learner。', flush=True)
                    while True:
                        transport.idle_tick()
                        time.sleep(.01)
        except KeyboardInterrupt:
            print('FIXED_EVAL_STOP_REQUESTED', flush=True)
        finally:
            try:
                if transport is not None:
                    transport.stop()
            finally:
                try:
                    if actor is not None:
                        actor.close_pipeline()
                finally:
                    try:
                        if transport is not None:
                            transport.close()
                    finally:
                        try:
                            if actor is not None:
                                actor.state('CLOSED', error=failed)
                        finally:
                            for sig, handler in handlers.items():
                                signal.signal(sig, handler)
