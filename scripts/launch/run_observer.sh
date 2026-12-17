#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_DIR="${1:-$ROOT/runs/session_$(date +%Y%m%d_%H%M%S)}"
PORT="${PORT:-8791}"
exec bash "$ROOT/scripts/a_insertion_collect.sh" online \
  --output "$RUN_DIR" \
  --port "$PORT" \
  --start-sensors \
  --physical-start-only \
  --native-packets \
  --config "$ROOT/configs/runtime/config.json" \
  --profile "$ROOT/configs/runtime/profile.json" \
  --marker-mount "$ROOT/configs/runtime/mount.json" \
  --timing-profile "$ROOT/configs/runtime/qualified_timing_profile_75ms.json"
