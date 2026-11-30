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
    arm_dir="$run/${arm}_msprof"
    if [[ ! -d "$arm_dir" ]]; then
        echo "Missing profiler directory: $arm_dir" >&2
        exit 1
    fi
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

echo "Exported experiment 1 profiler data for: $run"
