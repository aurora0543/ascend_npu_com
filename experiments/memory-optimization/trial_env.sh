#!/usr/bin/env bash
set -eo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
mkdir -p "$ROOT_DIR/results"
exec 9>"$ROOT_DIR/results/.ais-bench-50.lock"
flock -n 9 || { echo "Another service trial holds the NPU lock" >&2; exit 2; }
source "$ROOT_DIR/tools/setup_env.sh"
exec python3 -u "$ROOT_DIR/experiments/memory-optimization/service_trial.py" "$@"
