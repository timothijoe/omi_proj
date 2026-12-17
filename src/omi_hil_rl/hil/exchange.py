"""Single-host episode handoff; actor stages on disk, learner owns replay writes."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch

from omi_hil_rl.training.transition_replay import CONTRACT_KEYS
from .networks import VERSION


def sync_directory(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


@contextmanager
def owner_lock(directory, role):
    """Fail immediately if another writer already owns this run/role."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (role + ".lock")).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another " + role + " owns this run") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class EpisodeSpool:
    def __init__(self, run, episode, contract, *, origin="online", policy_version=0, frame_writer=None):
        if origin not in ("online", "offline_demo", "scripted_demo"):
            raise ValueError("unknown origin")
        from omi_hil_rl.training.sim_feedback_contract import supported_rule_simulation
        if origin == "scripted_demo" and not supported_rule_simulation(contract):
            raise ValueError("scripted_demo is isolated to explicitly supported simulation contracts")
        self.directory = Path(run) / "episodes" / episode
        self.directory.mkdir(parents=True, exist_ok=False)
        self.contract, self.episode, self.origin = contract, episode, origin
        self.count = 0
        self.last = None
        self.frame_writer = frame_writer
        self.metadata = dict(episode=episode, contract=contract, origin=origin, policy_version=policy_version)
        if frame_writer is not None:
            from .observation_storage import VERSION
            self.metadata['observation_storage_version'] = VERSION
        atomic_json(self.directory / "staging.json", self.metadata)

    def append(self, observation, next_observation, reward, terminated, truncated, info):
        if self.origin == "scripted_demo" and info.get("action_source") != "scripted":
            raise ValueError("scripted demonstrations must preserve their actual action source")
        if self.last is not None and (self.last["terminated"] or self.last["truncated"]):
            raise ValueError("cannot append after episode termination")
        if info["episode"] != self.episode or info["step"] != self.count:
            raise ValueError("episode or step mismatch")
        metadata = {k: self.contract[k] for k in CONTRACT_KEYS}
        metadata.update(episode=self.episode, step=self.count, reward=float(reward),
            terminated=bool(terminated), truncated=bool(truncated),
            observation_time_ns=int(info["observation_time_ns"]), next_observation_time_ns=int(info["next_observation_time_ns"]),
            action_source=info["action_source"], command_status=info["command_status"],
            episode_success=bool(info.get("is_success", terminated)))
        metadata['command_audit'] = info.get('command_audit', {})
        metadata['policy_version'] = info.get('policy_version', self.metadata['policy_version'])
        arrays = {}
        for name, obs in [('observation', observation), ('next_observation', next_observation)]:
            reference = self.frame_writer.encode(obs, self.directory) if self.frame_writer is not None else None
            if reference is None:
                arrays.update({name + '__' + k: v for k, v in obs.items()})
            else:
                metadata.setdefault('observation_storage', {})[name] = reference
        arrays.update(executed_action=info["executed_action"], metadata=np.asarray(json.dumps(metadata)))
        destination = self.directory / f"{self.count:06d}.npz"
        with destination.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        destination.with_suffix(".tmp").replace(destination)
        sync_directory(destination.parent)
        self.count += 1
        self.last = metadata

    def truncate_valid_prefix(self):
        """Timeout between commands: relabel the existing final step, add no action."""
        self.finish_valid_prefix(success=False)

    def finish_valid_prefix(self, *, success):
        """Attach a between-command operator outcome to the last valid transition."""
        if self.last is None or self.last["terminated"] or self.last["truncated"]:
            raise ValueError("an unfinished nonempty valid prefix is required")
        destination = self.directory / f"{self.count - 1:06d}.npz"
        with np.load(destination, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        metadata = json.loads(str(arrays["metadata"]))
        metadata.update(reward=float(success), terminated=success, truncated=not success,
                        episode_success=success, outcome_between_commands=True)
        arrays["metadata"] = np.asarray(json.dumps(metadata))
        with destination.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        destination.with_suffix(".tmp").replace(destination)
        sync_directory(destination.parent)
        self.last = metadata

    def finish(self, keep, *, reason=None):
        complete = self.last is not None and (self.last["terminated"] or self.last["truncated"])
        if keep and not complete:
            raise ValueError("incomplete episode cannot enter replay")
        metadata = dict(self.metadata, count=self.count, keep=bool(keep),
                        episode_success=bool(self.last and self.last["episode_success"]), reason=reason)
        if keep and self.origin == "scripted_demo" and not metadata["episode_success"]:
            raise ValueError("only successful complete scripted episodes are demonstrations")
        if keep and self.origin == "offline_demo":
            if not metadata["episode_success"]:
                raise ValueError("initial offline demo must be successful")
            for record in read_episode(self.directory, metadata):
                if record["action_source"] != "human":
                    raise ValueError("offline demo contains policy actions")
        atomic_json(self.directory / ("ready.json" if keep else "discarded.json"), metadata)
        return metadata


def read_episode(directory, manifest, *, reader=None):
    from .observation_storage import ObservationReader
    directory = Path(directory)
    reader = reader if reader is not None else ObservationReader()
    previous = None
    for index in range(manifest["count"]):
        with np.load(directory / f"{index:06d}.npz", allow_pickle=False) as arrays:
            record = json.loads(str(arrays["metadata"]))
            for name in ("observation", "next_observation"):
                record[name] = reader.observation(arrays, record, directory / f"{index:06d}.npz", name)
            record["executed_action"] = arrays["executed_action"].copy()
        if record["step"] != index or record["episode"] != manifest["episode"]:
            raise ValueError("spool episode or step mismatch")
        if previous is not None and (record["observation_time_ns"] != previous["next_observation_time_ns"]
            or previous["terminated"] or previous["truncated"]):
            raise ValueError("spool transition chronology mismatch")
        previous = record
        record["episode_success"] = manifest["episode_success"]
        yield record
    if previous is None or not (previous["terminated"] or previous["truncated"]):
        raise ValueError("spool has no final transition")


def import_ready(run, replay):
    """Clean checkpoint before receipt; journal detects interruption/duplicates.

    A dirty replay after a process crash is deliberately refused by disk_replay;
    no automatic partial-write recovery is claimed. With a clean checkpoint the
    pending journal verifies every imported slot before completing its receipt.
    """
    if getattr(replay, 'is_dual', False):
        return replay.import_ready(run)
    run = Path(run)
    journal = run / "import_pending.json"
    if journal.exists():
        pending = json.loads(journal.read_text())
        slots = [(pending["start"] + i) % replay.buffer.buffer_size for i in range(pending["count"])]
        if not all(replay.metadata(slot)["episode"] == pending["episode"] and
                   replay.metadata(slot)["step"] == i for i, slot in enumerate(slots)):
            raise RuntimeError("unfinished import; restore a clean replay backup before resuming")
        atomic_json(Path(pending["directory"]) / "imported.json", pending)
        journal.unlink()
    imported = 0
    for ready in sorted((run / "episodes").glob("*/ready.json")):
        if (ready.parent / "imported.json").exists():
            continue
        manifest = json.loads(ready.read_text())
        if manifest["contract"] != replay.contract or not manifest["keep"]:
            raise ValueError("episode handoff contract mismatch")
        if not 1 <= manifest["count"] <= replay.buffer.buffer_size:
            raise ValueError("episode exceeds replay capacity")
        # Validate the complete stream before modifying the destination ring.
        for record in read_episode(ready.parent, manifest):
            replay.validate(record, origin=manifest["origin"])
        pending = dict(directory=str(ready.parent.resolve()), episode=manifest["episode"],
                       count=manifest["count"], start=replay.buffer.pos)
        atomic_json(journal, pending)
        for record in read_episode(ready.parent, manifest):
            replay.append(record, origin=manifest["origin"])
        replay.buffer.checkpoint()
        atomic_json(ready.parent / "imported.json", pending)
        journal.unlink()
        imported += manifest["count"]
    return imported


def publish(run, agent):
    run = Path(run)
    if (run/'checkpoint_archive.json').exists():
        raise ValueError('checkpoint archives are immutable; create an explicit training fork')
    atomic_torch(run / "learner.pt", agent.checkpoint())
    atomic_torch(run / "actor.pt", dict(version=getattr(agent, 'model_version', VERSION), recipe=agent.recipe,
        contract=agent.contract, updates=agent.updates, actor=agent.actor.state_dict()))
