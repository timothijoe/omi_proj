#!/usr/bin/env bash
# Run only the MuJoCo visual adapter; no ROS transport or hardware launcher.
set -euo pipefail
omi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
sim_python="${OMI_SIM_PYTHON:-$omi_repo/.venv/bin/python}"
export PYTHONPATH="$omi_repo/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$sim_python" -m omi_hil_rl.training.shapeforge_train "$@"
