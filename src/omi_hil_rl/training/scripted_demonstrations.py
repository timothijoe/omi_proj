"""Immutable simulated teacher data, explicitly separate from human replay."""
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.type_aliases import DictReplayBufferSamples

from omi_hil_rl.hil.exchange import read_episode
from .shapeforge_config import sha256
from .transition_replay import CONTRACT_KEYS, _spaces, _array
from .sim_feedback_contract import supported_rule_simulation
from omi_hil_rl.hil.observation_storage import ObservationReader


class LazyRecords:
    """Validated immutable transition references; bounded frame cache."""
    def __init__(self, references):
        self.references = references
        self.reader = ObservationReader()

    def __len__(self):return len(self.references)

    def __getitem__(self, index):
        path, digest = self.references[index]
        if sha256(path) != digest:raise ValueError('demonstration transition changed')
        with np.load(path, allow_pickle=False) as arrays:
            record = json.loads(str(arrays['metadata']))
            for name in ('observation', 'next_observation'):
                record[name] = self.reader.observation(arrays, record, path, name)
            record['executed_action'] = arrays['executed_action'].copy()
        record['episode_success'] = True
        return record


class ScriptedDemonstrations:
    def __init__(self, directory, contract, *, split="training", lazy=False):
        self.directory = Path(directory).resolve()
        manifest = json.loads((self.directory / "dataset.json").read_text())
        if (manifest.get("version") not in ("shapeforge-scripted-demonstrations-v1", "shapeforge-scripted-demonstrations-v2") or
                manifest.get("contract") != contract or not supported_rule_simulation(contract)):
            raise ValueError("scripted demonstration simulation contract mismatch")
        if split not in ("training", "validation", "test"):
            raise ValueError("unknown demonstration split")
        episodes = manifest["episodes"]
        names = [e["episode"] for e in episodes]
        if len(names) != len(set(names)) or any(e["split"] not in ("training", "validation", "test") for e in episodes):
            raise ValueError("invalid or overlapping episode splits")
        observation_space, action_space = _spaces(contract)
        self.records = []
        references = []
        self.episode_ids = []
        for item in episodes:
            if item["split"] != split:
                continue
            directory = (self.directory / "episodes" / item["episode"]).resolve()
            if directory.parent != self.directory / "episodes":
                raise ValueError("invalid demonstration episode path")
            if sha256(directory / "ready.json") != item["ready_sha256"]:
                raise ValueError("demonstration manifest changed")
            ready = json.loads((directory / "ready.json").read_text())
            if ready["contract"] != contract or ready["origin"] != "scripted_demo" or ready["episode_success"] is not True:
                raise ValueError("expected a successful scripted demonstration")
            previous = None
            supervised_from = item.get('supervised_from_step', 0)
            if type(supervised_from) is not int or not 0 <= supervised_from < ready['count']:
                raise ValueError('invalid supervised demonstration suffix')
            if supervised_from and manifest['version'] != 'shapeforge-scripted-demonstrations-v2':
                raise ValueError('masked setup requires explicit v2 dataset')
            for record in read_episode(directory, ready):
                if sha256(directory / f"{record['step']:06d}.npz") != item["sample_sha256"][record["step"]]:
                    raise ValueError("demonstration transition changed")
                if record["action_source"] != "scripted" or any(record[k] != contract[k] for k in CONTRACT_KEYS):
                    raise ValueError("demonstration action source/contract mismatch")
                if not np.isfinite(record["reward"]) or type(record["terminated"]) is not bool or type(record["truncated"]) is not bool:
                    raise ValueError("invalid demonstration reward or termination")
                if record["next_observation_time_ns"] - record["observation_time_ns"] != 100_000_000:
                    raise ValueError("scripted demonstration must obey 10 Hz chronology")
                for field in ("observation", "next_observation"):
                    obs = record[field]
                    if set(obs) != set(observation_space.spaces):
                        raise ValueError("demonstration observation keys mismatch")
                    for key, space in observation_space.spaces.items():
                        _array(obs[key], space, key)
                    if obs["state"].any() or obs["tactile"].any():
                        raise ValueError("privileged teacher truth leaked into padded policy inputs")
                _array(record["executed_action"], action_space, "executed_action")
                if previous is not None and any(not np.array_equal(previous[k], record["observation"][k]) for k in previous):
                    raise ValueError("discontinuous demonstration history")
                previous = record["next_observation"]
                eligible = record['step'] >= supervised_from
                if manifest['version'] == 'shapeforge-scripted-demonstrations-v2':
                    expected_role = 'expert' if eligible else 'setup'
                    if record.get('command_audit', {}).get('demonstration_role') != expected_role:
                        raise ValueError('supervision suffix disagrees with recorded action role')
                if eligible:
                    if lazy:references.append((directory/f"{record['step']:06d}.npz", item['sample_sha256'][record['step']]))
                    else:self.records.append(record)
            if not record["terminated"] or record["truncated"]:
                raise ValueError("scripted demonstration lacks a successful terminal transition")
            self.episode_ids.append(item["episode"])
        if lazy:self.records = LazyRecords(references)
        if not self.records:
            raise ValueError("no successful demonstration samples in requested split")
        self.split = split
        self.manifest_sha256 = sha256(self.directory / "dataset.json")

    def __len__(self):
        return len(self.records)

    def batch(self, indices):
        records = [self.records[int(i)] for i in indices]
        observations = [{key: torch.from_numpy(np.stack([r[field][key] for r in records]))
                         for key in records[0][field]} for field in ("observation", "next_observation")]
        return DictReplayBufferSamples(observations=observations[0], next_observations=observations[1],
            actions=torch.from_numpy(np.stack([r["executed_action"] for r in records])),
            rewards=torch.tensor([[r["reward"]] for r in records], dtype=torch.float32),
            dones=torch.tensor([[float(r["terminated"])] for r in records], dtype=torch.float32))

    def sample(self, size):
        if size < 1:
            raise ValueError("positive demonstration batch size required")
        return self.batch(np.random.randint(len(self), size=size))


def mixed_batch(online, scripted):
    """Concatenate actual transitions; preserve terminations and observations."""
    return DictReplayBufferSamples(
        observations={k: torch.cat((online.observations[k], scripted.observations[k])) for k in online.observations},
        next_observations={k: torch.cat((online.next_observations[k], scripted.next_observations[k])) for k in online.next_observations},
        actions=torch.cat((online.actions, scripted.actions)), rewards=torch.cat((online.rewards, scripted.rewards)),
        dones=torch.cat((online.dones, scripted.dones)))
