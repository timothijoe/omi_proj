#!/usr/bin/env python3
"""Build the local Flow insertion scene and run one MuJoCo control step."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from omi_hil_rl.sim.flow_insertion import DEFAULT_RUNTIME, LocalInsertionEnv, build_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--seed", type=int, default=1210)
    parser.add_argument("--expert", action="store_true", help="take one scripted expert action")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="omi-flow-scene-") as directory:
        scene = Path(directory) / "scene.xml"
        provenance = build_scene(args.assets_root, scene)
        env = LocalInsertionEnv(scene)
        try:
            observation, reset_info = env.reset(seed=args.seed)
            action = env.expert() if args.expert else np.zeros(3, dtype=np.float32)
            next_observation, reward, terminated, truncated, step_info = env.step(action)
            print(json.dumps({
                "scene": provenance,
                "task": "local_flow_three_axis_insertion_v1",
                "observation_shape": list(observation.shape),
                "action": action.tolist(),
                "next_observation_shape": list(next_observation.shape),
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "reset": reset_info,
                "step": step_info,
            }, indent=2))
        finally:
            env.close()


if __name__ == "__main__":
    main()
