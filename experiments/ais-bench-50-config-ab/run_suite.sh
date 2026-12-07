#!/usr/bin/env bash
# Run supported service treatments sequentially on the shared two NPUs.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
suite=${AIS_BENCH_SUITE_DIR:-$repo/results/ais-bench-50-suite-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir "$suite"
profiles=(baseline experiment1-prefix-cache experiment2-batching experiment3-async-scheduling experiment4-prefill-budget experiment5-dp2 experiment6-dual-stream combined)
completed=()
failed=0
for profile in "${profiles[@]}"; do
    echo "Running $profile"
    if AIS_BENCH_WORK_DIR="$suite/$profile" bash "$here/run_profile.sh" "$profile" >"$suite/$profile.log" 2>&1; then
        completed+=("$suite/$profile")
        echo "$profile: completed"
    else
        failed=1
        echo "$profile: failed; see $suite/$profile.log" >&2
        touch "$suite/$profile/FAILED"
        if [[ -f "$suite/$profile/slo_summary.json" ]]; then
            completed+=("$suite/$profile")
        fi
    fi
done
if ((${#completed[@]})); then
    python3 "$here/report.py" "${completed[@]}"
    cp "$here/comparison.csv" "$here/results.md" "$suite/"
fi
if ((failed)); then
    touch "$suite/INCOMPLETE"
    exit 1
fi
touch "$suite/COMPLETE"
echo "Completed suite: $suite"
