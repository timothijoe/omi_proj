#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
CUDA_PYTHON="${CUDA_PYTHON:-$ROOT/.venv/bin/python}"
WORKER_DIR="${WORKER_DIR:-$ROOT/runs/worker_online}"
RUN_DIR="${1:?用法: bash scripts/launch/run_residual_worker.sh <RUN_DIR> [额外 --run 参数...]}"
shift
exec "$CUDA_PYTHON" -u -m omi_hil_rl.a_insertion.multirate.residual_worker \
  --base-checkpoint "$ROOT/models/stereo_tacformer_base.pt" \
  --output "$WORKER_DIR" \
  --run "$RUN_DIR" \
  --device cuda \
  --seed 42 \
  --utd 1 \
  --batch-size 128 \
  --n-step 8 \
  --cql-weight 0.45 \
  --cql-online-weight 0.50 \
  --demo-bc-weight 1.10 \
  --demo-bc-no-brake-z \
  --max-failure-tail-steps 60 \
  --residual-l2-weight 0.35 \
  --actor-rot-l2-weight 0.0 \
  --retreat-preserve-weight 5.0 \
  --forward-speed-weight 2.8 \
  --forward-speed-cap-dz 0.038 \
  --forward-speed-min-base-z 0.18 \
  --forward-speed-max-base-z 0.60 \
  --forward-speed-xy-sigma 0.17 \
  --forward-speed-rot-sigma 0.18 \
  --anti-hover-weight 0.0 \
  --high-force-soft-weight 1.45 \
  --high-force-soft-min-n 7.2 \
  --high-force-soft-damp-frac 0.10 \
  --latch-preserve-max-n 6.2 \
  --actor-q-lcb-beta 0.50 \
  --actor-q-norm-cap 1.50 \
  --anchor-l2-weight 0.45 \
  --actor-ema-tau 0.025 \
  --actor-lr-decay-updates 1500 \
  --actor-lr-min-scale 0.20 \
  --residual-scale 0.10,0.10,0.18,0.06,0.10,0.04 \
  --critic-warmup 2500 \
  --warmup-updates 2500 \
  --min-updates-per-episode 16 \
  --max-updates-per-episode 32 \
  --step-cost -0.025 \
  --lateral-force-penalty 0.008 \
  --axial-force-penalty 0.018 \
  --torque-penalty 0.022 \
  --rot-action-penalty 0.025 \
  --action-jerk-penalty 0.55 \
  --smoothness-clip 0.22 \
  --poll-seconds 1.0 \
  "$@"
