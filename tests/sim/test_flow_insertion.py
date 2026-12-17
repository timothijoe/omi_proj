"""Offline checks for the migrated local Flow insertion task."""
import numpy as np
import pytest

from omi_hil_rl.sim.flow_insertion import DEFAULT_RUNTIME, LocalInsertionEnv, build_scene


ASSETS_READY = all((DEFAULT_RUNTIME / path).is_dir() for path in (
    "assets/visual_bundles/r30_r19_I_legacy_interior_candidate_20261127",
    "runs/socket_local_v11_shoulders_20261207_v1/asset_local_v11_shoulders",
))


@pytest.mark.skipif(not ASSETS_READY, reason="private local insertion assets are not installed")
def test_reset_observe_and_take_one_action(tmp_path):
    scene = tmp_path / "scene.xml"
    provenance = build_scene(DEFAULT_RUNTIME, scene)
    assert provenance["visual_parts"] == 135
    assert scene.is_file()

    env = LocalInsertionEnv(scene)
    try:
        observation, initial = env.reset(seed=1210)
        repeated_observation, repeated = env.reset(seed=1210)
        np.testing.assert_array_equal(observation, repeated_observation)
        assert initial == repeated
        assert env.observation_space.contains(observation)

        action = env.expert()
        next_observation, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(next_observation)
        assert np.isfinite(reward)
        assert not (terminated and truncated)
        assert info["failure"] is None
    finally:
        env.close()


@pytest.mark.skipif(not ASSETS_READY, reason="private local insertion assets are not installed")
def test_scripted_policy_completes_contact_insertion(tmp_path):
    scene = tmp_path / "scene.xml"
    build_scene(DEFAULT_RUNTIME, scene)
    env = LocalInsertionEnv(scene)
    try:
        env.reset(seed=13)
        while not env.done:
            _, _, _, _, info = env.step(env.expert())
        assert info["success"]
        assert info["failure"] is None
        assert info["depth_mm"] == pytest.approx(50.0, abs=0.35)
    finally:
        env.close()


@pytest.mark.skipif(not ASSETS_READY, reason="private local insertion assets are not installed")
def test_optional_angular_environment_and_waypoint_wrapper(tmp_path):
    import json

    from omi_hil_rl.sim.flow_insertion.pose import PoseInsertionEnv, add_tip_servos
    from omi_hil_rl.sim.flow_insertion.waypoints import WaypointInsertionEnv

    scene = tmp_path / "scene.xml"
    build_scene(DEFAULT_RUNTIME, scene)
    geometry = json.loads((DEFAULT_RUNTIME / "assets/sim_insertion/r06/asset_manifest.json").read_text())
    add_tip_servos(scene, geometry["leading_tip_y_mm"] / 1000)

    env = PoseInsertionEnv(scene, angle_deg=2.0, lateral_mm=3.5)
    try:
        observation, _ = env.reset(seed=2505564609)
        assert observation.shape == (21,)
        assert env.action_space.shape == (6,)
        assert env.action_space.contains(env.expert())
        while not env.base.done:
            _, _, _, _, info = env.step(env.expert())
        assert info["success"]
        assert info["final_angle_deg"] < 0.15
    finally:
        env.close()

    base = PoseInsertionEnv(scene, angle_deg=2.0, lateral_mm=3.5)
    env = WaypointInsertionEnv(base)
    try:
        observation, _ = env.reset(seed=2505564609)
        assert observation.shape == (21,)
        assert env.action_space.shape == (30,)
        next_observation, _, terminated, truncated, info = env.step(np.zeros(30, np.float32))
        assert next_observation.shape == (21,)
        assert not (terminated and truncated)
        assert info["servo_ticks"] == 10
    finally:
        env.close()
