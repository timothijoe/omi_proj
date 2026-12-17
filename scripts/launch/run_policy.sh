#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_DIR="${1:?用法: bash scripts/launch/run_policy.sh <RUN_DIR> <QUALIFICATION_JSON> [POLICY_INDEX_JSON]}"
QUAL_JSON="${2:?缺少 qualification JSON 路径}"
POLICY_INDEX="${3:-$ROOT/models/latest_actor.json}"
CHECKPOINT="${CHECKPOINT:-$ROOT/models/residual_actor.pt}"
ACTOR_OUT="${ACTOR_OUT:-$RUN_DIR/trials/actor_live}"
exec bash "$ROOT/scripts/a_insertion_collect.sh" policy \
  --multirate-bc \
  --checkpoint "$CHECKPOINT" \
  --policy-index "$POLICY_INDEX" \
  --qualification "$QUAL_JSON" \
  --run "$RUN_DIR" \
  --output "$ACTOR_OUT" \
  --anti-stall \
  --force-guard \
  --device cpu
