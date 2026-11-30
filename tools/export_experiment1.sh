#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -ne 1 ]]; then
    echo "Usage: bash tools/export_experiment1.sh <experiment1 result directory>" >&2
    exit 2
fi

run="$1"
if [[ "$run" != /* ]]; then
    run="$ROOT/$run"
fi
if [[ ! -d "$run" ]]; then
    echo "Result directory does not exist: $run" >&2
    exit 1
fi

for arm in baseline prefix_cache; do
    arm_profiles=("$run"/"${arm}"_r??_[a-d]_msprof)
    arm_count=0
    for arm_dir in "${arm_profiles[@]}"; do
        [[ -d "$arm_dir" ]] || continue
        arm_count=$((arm_count + 1))
        found=0
        for prof in "$arm_dir"/PROF_*; do
            [[ -d "$prof" ]] || continue
            found=1
            msprof --export=on --output="$(realpath "$prof")"
        done
        if [[ $found -eq 0 ]]; then
            echo "No PROF_* directories found in: $arm_dir" >&2
            exit 1
        fi
    done
    if [[ $arm_count -lt 2 ]]; then
        echo "Expected repeated $arm profiler directories under: $run" >&2
        exit 1
    fi
done

echo "Exported experiment 1 profiler data for: $run"
