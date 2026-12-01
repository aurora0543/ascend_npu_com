#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)

if [[ $# -ne 2 ]]; then
    echo "Usage: bash tools/analyze_run.sh <experiment ID> <completed run directory>" >&2
    exit 2
fi

experiment=$1
run=$(cd "$2" && pwd -P)
if [[ "$experiment" == experiment1 ]]; then
    bash "$repo/tools/export_experiment1.sh" "$run"
fi

analysis="$run/analysis"
python3 "$repo/tools/plot.py" "$experiment" --run "$run" --output-dir "$analysis"
python3 "$repo/tools/export_cost_metrics.py" "$experiment" "$run" --output "$analysis/metrics.csv"
touch "$analysis/COMPLETE"
if [[ -n "${EXPERIMENT_RESULT_FILE:-}" ]]; then
    printf '%s\n' "$analysis" > "$EXPERIMENT_RESULT_FILE"
fi
echo "Analysis directory: $analysis"
