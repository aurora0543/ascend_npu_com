#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -ne 1 ]]; then
    echo "Usage: bash tools/export_experiment1.sh <experiment1 result directory>" >&2
    exit 2
fi
run="$1"
[[ "$run" == /* ]] || run="$ROOT/$run"
[[ -d "$run" ]] || { echo "Result directory does not exist: $run" >&2; exit 1; }

for arm in baseline prefix_cache; do
    arm_dirs=("$run"/"${arm}"_r??_[a-d]_msprof)
    arm_count=0
    for arm_dir in "${arm_dirs[@]}"; do
        [[ -d "$arm_dir" ]] || continue
        arm_count=$((arm_count + 1))
        profiles=("$arm_dir"/PROF_*)
        found=0
        for prof in "${profiles[@]}"; do
            [[ -d "$prof" ]] || continue
            [[ -d "$prof/device_1" ]] || continue
            found=1
            db="$prof/device_1/sqlite/hccl_single_device.db"
            if [[ ! -s "$db" ]]; then
                echo "Exporting HCCL data from $prof"
                msprof --export=on --output="$(realpath "$prof")"
            fi
            if [[ -s "$db" ]]; then
                rows=$(python3 - "$db" <<'PY_DB'
import sqlite3,sys
conn=sqlite3.connect(f"file:{sys.argv[1]}?mode=ro",uri=True)
try:
    print(conn.execute("SELECT count(*) FROM HcclOpReport").fetchone()[0])
finally:
    conn.close()
PY_DB
)
                if [[ "$rows" -gt 0 ]]; then
                    echo "Using device_1 HCCL database: $db"
                    break
                fi
            fi
        done
        if [[ $found -eq 0 ]]; then
            echo "No PROF_* directories under: $arm_dir" >&2
            exit 1
        fi
    done
    if [[ $arm_count -lt 2 ]]; then
        echo "Expected two ABBA profiler collections for $arm under $run" >&2
        exit 1
    fi
    usable=$(find "$run" -path "*/${arm}_r??_[a-d]_msprof/PROF_*/device_1/sqlite/hccl_single_device.db" \
        -type f -size +0c | wc -l)
    if [[ $usable -lt 2 ]]; then
        echo "Expected at least two usable device_1 HCCL databases for $arm in $run" >&2
        exit 1
    fi
done
echo "Exported experiment 1 profiler data for: $run"
