#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
EXP_DIR="$ROOT_DIR/experiments/ais-bench-50-config-ab"
PROFILE=${1:-}
[[ -n "$PROFILE" ]] || { echo "Usage: bash $0 baseline|1|2|3|4|5|6|1+2" >&2; exit 2; }
MODEL_DIR=${MODEL_DIR:-$ROOT_DIR/models/Qwen2.5-7B-Instruct}
PORT=${AIS_BENCH_PORT:-1025}
OUTPUT_TOKENS=${AIS_BENCH_OUTPUT_TOKENS:-128}
CONCURRENCY=${AIS_BENCH_CONCURRENCY:-50}
SERVICE_ROOT=${MINDIE_SERVICE_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-service}
SERVICE_BIN="$SERVICE_ROOT/bin/mindieservice_daemon"
RESULT_DIR=${AIS_BENCH_WORK_DIR:-$ROOT_DIR/results/ais-bench-50-$PROFILE-$(date -u +%Y%m%dT%H%M%SZ)}
[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/tokenizer.json" ]] || { echo "Incomplete MODEL_DIR: $MODEL_DIR" >&2; exit 2; }
[[ -x "$SERVICE_BIN" ]] || { echo "Missing MindIE daemon: $SERVICE_BIN" >&2; exit 2; }
command -v ais_bench >/dev/null || { echo "ais_bench is not on PATH" >&2; exit 2; }
mkdir -p "$ROOT_DIR/results"
exec 9>"$ROOT_DIR/results/.ais-bench-50.lock"
flock -n 9 || { echo "Another AIS-Bench 50 service trial holds the NPU lock" >&2; exit 2; }
python3 "$EXP_DIR/cleanup_stale_shm.py"
mkdir -p "$RESULT_DIR"
RESULT_DIR=$(cd "$RESULT_DIR" && pwd -P)
export MODEL_DIR AIS_BENCH_PORT="$PORT" AIS_BENCH_DATA="$RESULT_DIR/prompts.jsonl"

python3 "$EXP_DIR/profiles.py" "$PROFILE" "$RESULT_DIR" "$MODEL_DIR" "$PORT" "$ROOT_DIR" "$OUTPUT_TOKENS" "$CONCURRENCY"

set +u
source "$ROOT_DIR/tools/setup_env.sh"
set -u
unset ATB_PROFILING_ENABLE PROFILING_MODE PROFILING_OPTIONS
read -r MINDIE_ASYNC_SCHEDULING_ENABLE ATB_USE_TILING_COPY_STREAM < <(
    python3 - "$RESULT_DIR/treatment.json" <<'PY_FLAGS'
import json, sys
env = json.load(open(sys.argv[1]))["environment"]
print(env["MINDIE_ASYNC_SCHEDULING_ENABLE"], env["ATB_USE_TILING_COPY_STREAM"])
PY_FLAGS
)
export MINDIE_ASYNC_SCHEDULING_ENABLE ATB_USE_TILING_COPY_STREAM

printf 'MINDIE_ASYNC_SCHEDULING_ENABLE=%s\nATB_USE_TILING_COPY_STREAM=%s\n' \
    "$MINDIE_ASYNC_SCHEDULING_ENABLE" "$ATB_USE_TILING_COPY_STREAM" >>"$RESULT_DIR/run_metadata.txt"
echo "Profile=$PROFILE, 50 AIS-Bench requests; output report is restricted to TTFT and TPOT."
{ df -h /dev/shm; cat /sys/fs/cgroup/memory/memory.oom_control; } >"$RESULT_DIR/memory_before.txt"
"$SERVICE_BIN" --config-file "$RESULT_DIR/mindie.json" >"$RESULT_DIR/mindie.log" 2>&1 &
SERVICE_PID=$!
cleanup() {
    if kill -0 "$SERVICE_PID" 2>/dev/null; then
        kill -TERM "$SERVICE_PID" 2>/dev/null || true
        for _ in $(seq 1 90); do
            kill -0 "$SERVICE_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$SERVICE_PID" 2>/dev/null || true
        wait "$SERVICE_PID" 2>/dev/null || true
    fi
    { df -h /dev/shm; cat /sys/fs/cgroup/memory/memory.oom_control; } >"$RESULT_DIR/memory_after.txt"
    if [[ ! -f "$RESULT_DIR/COMPLETE" ]]; then touch "$RESULT_DIR/FAILED"; fi
    python3 "$EXP_DIR/cleanup_stale_shm.py"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
deadline=$((SECONDS + ${STARTUP_TIMEOUT:-900}))
ready=0
while (( SECONDS < deadline )); do
    if python3 - "$PORT" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models", timeout=2) as response: json.load(response)
PY
    then ready=1; break; fi
    if ! kill -0 "$SERVICE_PID" 2>/dev/null; then tail -80 "$RESULT_DIR/mindie.log" >&2; exit 1; fi
    sleep 2
done
[[ "$ready" == 1 ]] || { echo "MindIE startup timed out" >&2; tail -80 "$RESULT_DIR/mindie.log" >&2; exit 1; }
set -o pipefail
if ais_bench "$RESULT_DIR/ais_bench_50.py" --mode perf --num-prompts "$CONCURRENCY" --max-num-workers 1 --work-dir "$RESULT_DIR/ais_bench" 2>&1 | tee "$RESULT_DIR/ais_bench.log"; then
    benchmark_status=0
else
    benchmark_status=$?
    touch "$RESULT_DIR/FAILED"
    # Preserve request-level failure rates when AIS-Bench has written details,
    # even if its percentile calculator rejects an all-failed workload.
    python3 "$EXP_DIR/summarize.py" "$RESULT_DIR" || true
    exit "$benchmark_status"
fi
rg 'TTFT|TPOT' "$RESULT_DIR/ais_bench.log" >"$RESULT_DIR/metrics.txt"
[[ $(rg -c 'TTFT|TPOT' "$RESULT_DIR/metrics.txt") -ge 2 ]]
python3 "$EXP_DIR/summarize.py" "$RESULT_DIR"
touch "$RESULT_DIR/COMPLETE"
echo "TTFT/TPOT summary: $RESULT_DIR/metrics.txt"
