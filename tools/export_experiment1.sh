#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ $# -ne 1 ]]; then
    echo "Usage: bash tools/export_experiment1.sh <experiment1 result directory>" >&2
    exit 2
fi
run=$1
[[ "$run" == /* ]] || run="$ROOT/$run"
[[ -f "$run/COMPLETE" ]] || { echo "No completed profiled run at $run" >&2; exit 1; }
exec python3 "$ROOT/tools/export_experiment1.py" "$run"
