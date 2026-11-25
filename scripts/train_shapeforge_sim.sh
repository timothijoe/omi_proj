#!/usr/bin/env bash
# Run only the MuJoCo visual adapter; no ROS transport or hardware launcher.
set -euo pipefail
omi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
shape_repo="${OMI_SHAPEFORGE_REPO:-$(dirname -- "$omi_repo")/omi_shapeforge}"
sim_python="${OMI_SIM_PYTHON:-/data/omi_runtime/envs/omi_sim_train/bin/python}"
export PYTHONPATH="$omi_repo/src:$shape_repo/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$sim_python" -m omi_hil_rl.training.shapeforge_train "$@"
