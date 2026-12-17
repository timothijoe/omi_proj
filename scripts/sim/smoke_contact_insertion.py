#!/usr/bin/env python3
"""Build the local contact scene and run one privileged teacher action."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from omi_hil_rl.sim.insertion import (
    DEFAULT_CONTACT_ASSET,
    DEFAULT_SOURCE_SCENE,
    ContactInsertionEnv,
    ContactInsertionTeacher,
    build_contact_scene,
    build_vision_scene,
)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Contact scenes are built in two stages.  This smoke starts from the
    # original URDF scene, creates the dual-camera parent in the temporary
    # directory, then mounts the contact asset into that parent.
    parser.add_argument("--source-scene", type=Path, default=DEFAULT_SOURCE_SCENE)
    parser.add_argument("--asset", type=Path, default=DEFAULT_CONTACT_ASSET)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="omi-contact-insertion-") as directory:
        root = Path(directory)
        source = root / "vision"
        scene = root / "contact"
        build_vision_scene(args.source_scene, source)
        manifest = build_contact_scene(source, args.asset, scene)
        env = ContactInsertionEnv(scene, max_steps=350)
        teacher = ContactInsertionTeacher()
        try:
            observation, reset_info = env.reset(seed=args.seed)
            action, teacher_info = teacher.act(env)
            next_observation, reward, terminated, truncated, info = env.step(action)
            print(json.dumps(json_safe({
                "asset_id": manifest["asset_id"],
                "scene_sha256": manifest["scene_sha256"],
                "observation_shape": list(observation["rgb"].shape),
                "action": np.asarray(action).tolist(),
                "teacher": teacher_info,
                "next_observation_shape": list(next_observation["rgb"].shape),
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "reset": reset_info,
                "step": info,
            }), indent=2))
        finally:
            env.close()


if __name__ == "__main__":
    main()
