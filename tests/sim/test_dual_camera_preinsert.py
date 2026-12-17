"""Offline tests for the migrated dual-camera URDF pre-insertion task."""
import numpy as np
from pathlib import Path

from omi_hil_rl.sim.insertion import (
    DEFAULT_SOURCE_SCENE,
    DualCameraPreinsertEnv,
    build_vision_scene,
)
from omi_hil_rl.training.shapeforge_config import ShapeForgeConfig, make_sim_environment


def make_environment(tmp_path, *, max_steps=100):
    scene_dir = tmp_path / "scene"
    manifest = build_vision_scene(DEFAULT_SOURCE_SCENE, scene_dir)
    return DualCameraPreinsertEnv(scene_dir, max_steps=max_steps), manifest


def test_dual_camera_history_padding_and_same_simulation_clock(tmp_path):
    env, manifest = make_environment(tmp_path)
    config = ShapeForgeConfig.from_scene(Path(manifest["scene"]).parent)
    env.close()
    env = make_sim_environment(config)
    try:
        observation, reset_info = env.reset(seed=7)
        assert env.observation_space.contains(observation)
        np.testing.assert_array_equal(observation["history_mask"], [0] * 9 + [1])
        assert not observation["camera_mask"][:-1].any()
        assert observation["camera_mask"][-1].all()
        assert len(set(reset_info["camera_time_ns"].values())) == 1

        next_observation, _, _, _, info = env.step(env.scripted_action())
        assert env.observation_space.contains(next_observation)
        np.testing.assert_array_equal(next_observation["rgb"][:-1], observation["rgb"][1:])
        np.testing.assert_array_equal(
            next_observation["wrist_rgb"][:-1], observation["wrist_rgb"][1:]
        )
        assert info["simulation_time_ns"] - reset_info["simulation_time_ns"] == 100_000_000
        assert len(set(info["camera_time_ns"].values())) == 1
        assert not next_observation["state"].any()
        assert not next_observation["tactile"].any()
    finally:
        env.close()


def test_scripted_preinsert_reaches_the_fixed_goal_without_contact(tmp_path):
    env, manifest = make_environment(tmp_path)
    try:
        assert manifest["camera_calibrated"] is False
        observation, _ = env.reset(seed=7)
        initial = {key: value.copy() for key, value in observation.items()}
        for _ in range(env.max_steps):
            observation, _, terminated, truncated, info = env.step(env.scripted_action())
            if terminated or truncated:
                break
        assert terminated and info["is_success"]
        assert not truncated
        assert info["contacts_enabled"] is False
        assert info["tcp_error_m"] < .003

        reset, _ = env.reset(seed=7)
        for key in initial:
            np.testing.assert_array_equal(initial[key], reset[key])
    finally:
        env.close()
