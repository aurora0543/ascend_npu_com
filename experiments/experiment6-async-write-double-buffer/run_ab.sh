#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
: "${BASELINE_CMD:?Set BASELINE_CMD to the baseline launch command}"
: "${VARIANT_CMD:?Set VARIANT_CMD to the async-write/double-buffer launch command}"

out=${OUTPUT_DIR:-"$repo/results/experiment6-async-write-double-buffer-$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$(dirname "$out")"
mkdir "$out" || { echo "Output directory already exists: $out" >&2; exit 2; }
printf 'experiment=6\nstarted_utc=%s\nbaseline_command=%s\nvariant_command=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$BASELINE_CMD" "$VARIANT_CMD" > "$out/run_metadata.txt"

run_arm() {
    local name=$1 command=$2 start end status
    start=$(date +%s%N)
    set +e
    bash -lc "$command" 2>&1 | tee "$out/$name.log"
    status=${PIPESTATUS[0]}
    set -e
    end=$(date +%s%N)
    python3 - "$name" "$start" "$end" "$status" "$out/timing.csv" <<'PY'
import csv, sys
from pathlib import Path
name, start, end, status, path = sys.argv[1:]
file = Path(path)
new = not file.exists()
with file.open("a", newline="") as stream:
    writer = csv.writer(stream)
    if new:
        writer.writerow(["arm", "wall_time_seconds", "exit_code"])
    writer.writerow([name, f"{(int(end)-int(start))/1e9:.3f}", status])
PY
    if ((status != 0)); then
        echo "$name command failed with exit code $status (see $out/$name.log)" >&2
        return "$status"
    fi
}

run_arm baseline "$BASELINE_CMD"
run_arm variant "$VARIANT_CMD"
touch "$out/COMPLETE"
echo "Measurements saved to $out (wall time and logs only; add device profiler exports from each command for communication counters)."
