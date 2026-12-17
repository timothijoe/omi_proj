#!/usr/bin/env python3
"""Build the local dual-camera scene and run one scripted pre-insertion step."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from omi_hil_rl.sim.insertion import (
    DEFAULT_SOURCE_SCENE,
    DualCameraPreinsertEnv,
    build_vision_scene,
)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-scene", type=Path, default=DEFAULT_SOURCE_SCENE)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="omi-dual-camera-") as directory:
        output = Path(directory) / "scene"
        scene_manifest = build_vision_scene(args.source_scene, output)
        env = DualCameraPreinsertEnv(output)
        try:
            observation, reset_info = env.reset(seed=args.seed)
            next_observation, reward, terminated, truncated, step_info = env.step(env.scripted_action())
            print(json.dumps(json_safe({
                "source_scene": str(args.source_scene),
                "scene_sha256": scene_manifest["scene_sha256"],
                "observation_shapes": {key: list(value.shape) for key, value in observation.items()},
                "camera_mask": observation["camera_mask"][-1].tolist(),
                "next_observation_shapes": {
                    key: list(value.shape) for key, value in next_observation.items()
                },
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "reset": reset_info,
                "step": step_info,
            }), indent=2))
        finally:
            env.close()


if __name__ == "__main__":
    main()
