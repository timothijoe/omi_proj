#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
exec bash "$ROOT/scripts/insertion_v2_teleop.sh" receiver "$@"
