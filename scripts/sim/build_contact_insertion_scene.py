#!/usr/bin/env python3
"""Build the local URDF contact-insertion scene from private project assets."""
import argparse
import json
from pathlib import Path

from omi_hil_rl.sim.insertion import (
    DEFAULT_CONTACT_ASSET,
    DEFAULT_CONTACT_OUTPUT,
    DEFAULT_CONTACT_SOURCE_SCENE,
    build_contact_scene,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-scene", type=Path, default=DEFAULT_CONTACT_SOURCE_SCENE)
    parser.add_argument("--asset", type=Path, default=DEFAULT_CONTACT_ASSET)
    parser.add_argument("--output", type=Path, default=DEFAULT_CONTACT_OUTPUT)
    args = parser.parse_args()
    report = build_contact_scene(args.source_scene, args.asset, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
