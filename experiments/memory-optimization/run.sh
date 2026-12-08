#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
PROFILE=${1:?Usage: run.sh baseline-tp2|baseline-single|prefix-cache-tp2|dynamic-batch-tp2}
case "$PROFILE" in
  baseline-tp2) DEVICE_IDS=0,1; RUN_PROFILE=baseline ;;
  baseline-single) DEVICE_IDS=0; RUN_PROFILE=baseline ;;
  prefix-cache-tp2) DEVICE_IDS=0,1; RUN_PROFILE=prefix-cache-tp2 ;;
  dynamic-batch-tp2) DEVICE_IDS=0,1; RUN_PROFILE=dynamic-batch-tp2 ;;
  *) echo "Unknown profile: $PROFILE" >&2; exit 2 ;;
esac
export MODEL_DIR=${MODEL_DIR:-$ROOT_DIR/models/DeepSeek-R1-Distill-Qwen-14B-FP16}
export AIS_BENCH_DEVICE_IDS=$DEVICE_IDS
export AIS_BENCH_WORK_DIR=${AIS_BENCH_WORK_DIR:-$ROOT_DIR/results/memory-$PROFILE-$(date -u +%Y%m%dT%H%M%SZ)}
export AIS_BENCH_OUTPUT_TOKENS=${AIS_BENCH_OUTPUT_TOKENS:-128}
mkdir -p "$AIS_BENCH_WORK_DIR"
while true; do
  printf '\n--- %s ---\n' "$(date -u +%FT%TZ)" >>"$AIS_BENCH_WORK_DIR/npu_memory.log"
  npu-smi info >>"$AIS_BENCH_WORK_DIR/npu_memory.log" 2>&1 || true
  sleep 2
done &
MONITOR_PID=$!
cleanup() { kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true; }
trap cleanup EXIT
set +e
bash "$ROOT_DIR/experiments/ais-bench-50-config-ab/run_profile.sh" "$RUN_PROFILE"
STATUS=$?
set -e
cleanup
ARCHIVE_DIR="$ROOT_DIR/experiments/memory-optimization/history/$(date -u +%Y%m%dT%H%M%SZ)/$PROFILE"
mkdir -p "$(dirname "$ARCHIVE_DIR")"
cp -a "$AIS_BENCH_WORK_DIR" "$ARCHIVE_DIR"
echo "Archived run: $ARCHIVE_DIR"
exit "$STATUS"
