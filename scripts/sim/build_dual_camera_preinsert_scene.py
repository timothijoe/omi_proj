#!/usr/bin/env python3
"""Build a local two-camera URDF pre-insertion scene."""
import argparse
import json
from pathlib import Path

from omi_hil_rl.sim.insertion import DEFAULT_SOURCE_SCENE, build_vision_scene


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "local/sim/insertion/dual_camera_preinsert_scene"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-scene", type=Path, default=DEFAULT_SOURCE_SCENE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = build_vision_scene(args.source_scene, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
