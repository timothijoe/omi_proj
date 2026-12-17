#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
VENV_PYTHON="${VENV_PYTHON:-$ROOT/.venv/bin/python}"
RUN_DIR="${1:?用法: bash scripts/launch/run_dashboard.sh <RUN_DIR> <WORKER_DIR> <ACTOR_DIR>}"
WORKER_DIR="${2:?缺少 WORKER_DIR}"
ACTOR_DIR="${3:?缺少 ACTOR_DIR}"
PORT="${PORT:-8792}"
exec "$VENV_PYTHON" -m omi_hil_rl.a_insertion.companion_dashboard \
  --run "$RUN_DIR" \
  --worker "$WORKER_DIR" \
  --actor "$ACTOR_DIR" \
  --port "$PORT"
