"""Simulation contract isolation and replay end-of-episode semantics."""
from dataclasses import replace
import json

import numpy as np
import pytest

from omi_hil_rl.hil.config import HILConfig
from omi_hil_rl.training.shapeforge_config import ShapeForgeConfig, sha256
from omi_hil_rl.training.transition_replay import TransitionReplay, CONTRACT_KEYS


def test_scene_hash_and_sim_contract_isolation(tmp_path):
    scene = tmp_path / "scene.xml"
    scene.write_text("<mujoco/>")
    (tmp_path / "robot_manifest.json").write_text(json.dumps(dict(
        task="rigid-held-module-preinsert-v1", scene_sha256=sha256(scene))))
    cfg = ShapeForgeConfig.from_scene(tmp_path, 2)
    contract = cfg.replay_contract()
    assert all(contract[k] != HILConfig().replay_contract()[k] for k in CONTRACT_KEYS if k != "action_semantics")
    assert contract["config"]["transport"] == "mujoco"
    assert contract["observations"] == HILConfig().replay_contract()["observations"]
    with pytest.raises(ValueError):
        replace(cfg, transport="ros")
    scene.write_text("<mujoco model='changed'/>")
    with pytest.raises(ValueError, match="hash"):
        ShapeForgeConfig.from_scene(tmp_path)


@pytest.mark.parametrize("terminal", [False, True])
def test_sim_timeout_bootstraps_but_success_does_not(tmp_path, terminal):
    contract = ShapeForgeConfig("unused", "scene", "manifest", 1).replay_contract()
    obs = {key: np.zeros(spec["shape"], dtype=spec["dtype"]) for key, spec in contract["observations"].items()}
    obs["history_mask"][-1] = 1
    obs["camera_mask"][-1] = 1
    record = {key: contract[key] for key in CONTRACT_KEYS}
    record.update(episode="sim", step=0, observation_time_ns=1, next_observation_time_ns=100_000_001,
                  observation=obs, next_observation=obs, reward=float(terminal), terminated=terminal,
                  truncated=not terminal, action_source="policy", executed_action=np.zeros(6))
    with TransitionReplay(tmp_path / "replay", contract, 2, prefetch=False) as replay:
        replay.append(record)
        assert float(replay.buffer.sample(1).dones.item()) == float(terminal)
        wrong = dict(record, action_contract=HILConfig().replay_contract()["action_contract"])
        with pytest.raises(ValueError, match="action_contract"):
            replay.append(wrong)
    with pytest.raises(ValueError, match="contract mismatch"):
        TransitionReplay.reopen(tmp_path / "replay", expected_contract=HILConfig().replay_contract(), prefetch=False)
