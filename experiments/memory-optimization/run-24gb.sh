#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
MODEL_DIR=${MODEL_DIR:-$ROOT_DIR/models/DeepSeek-R1-Distill-Qwen-14B-W8A8}
RESERVE_GIB=${RESERVE_GIB:-18}
CONCURRENCY=${AIS_BENCH_CONCURRENCY:-8}
OUTPUT_TOKENS=${AIS_BENCH_OUTPUT_TOKENS:-64}
DEVICE_IDS=${AIS_BENCH_DEVICE_IDS:-0,1}
PROFILE=${AIS_BENCH_PROFILE:-dynamic-batch-tp2}
WORLD_SIZE=$(awk -F, '{print NF}' <<<"$DEVICE_IDS")
[[ -f "$MODEL_DIR/quant_model_weight_w8a8.safetensors.index.json" ]] || {
  echo "No complete W8A8 checkpoint at $MODEL_DIR" >&2
  exit 2
}
export MODEL_DIR AIS_BENCH_DEVICE_IDS="$DEVICE_IDS" AIS_BENCH_CONCURRENCY="$CONCURRENCY"
export AIS_BENCH_OUTPUT_TOKENS="$OUTPUT_TOKENS"
export AIS_BENCH_WORK_DIR=${AIS_BENCH_WORK_DIR:-$ROOT_DIR/results/memory-w8a8-tp2-${CONCURRENCY}c-24gb-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$AIS_BENCH_WORK_DIR"
set +u
source "$ROOT_DIR/tools/setup_env.sh"
set -u
python3 "$ROOT_DIR/experiments/memory-optimization/reserve_npu_memory.py" \
  --devices "$DEVICE_IDS" --reserve-gib "$RESERVE_GIB" >"$AIS_BENCH_WORK_DIR/reservation.log" 2>&1 &
RESERVER_PID=$!
cleanup() { kill "$RESERVER_PID" 2>/dev/null || true; wait "$RESERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 90); do
  if [[ $(grep -c 'reserved' "$AIS_BENCH_WORK_DIR/reservation.log" 2>/dev/null || true) -eq "$WORLD_SIZE" ]]; then break; fi
  if ! kill -0 "$RESERVER_PID" 2>/dev/null; then cat "$AIS_BENCH_WORK_DIR/reservation.log" >&2; exit 1; fi
  sleep 2
done
[[ $(grep -c 'reserved' "$AIS_BENCH_WORK_DIR/reservation.log") -eq "$WORLD_SIZE" ]] || {
  cat "$AIS_BENCH_WORK_DIR/reservation.log" >&2
  echo "NPU reservation timed out" >&2
  exit 1
}
npu-smi info >"$AIS_BENCH_WORK_DIR/reserved_before.txt"
echo "Model=$MODEL_DIR; devices=$DEVICE_IDS; reserved=${RESERVE_GIB} GiB/card; target available HBM about 24 GiB/card; concurrency=$CONCURRENCY; output=$OUTPUT_TOKENS" >"$AIS_BENCH_WORK_DIR/experiment.txt"
bash "$ROOT_DIR/experiments/ais-bench-50-config-ab/run_profile.sh" "$PROFILE" || RUN_STATUS=$?
npu-smi info >"$AIS_BENCH_WORK_DIR/after_service.txt" || true
cleanup
ARCHIVE_DIR="$ROOT_DIR/experiments/memory-optimization/history/$(date -u +%Y%m%dT%H%M%SZ)/w8a8-${PROFILE}-${CONCURRENCY}c-24gb"
mkdir -p "$(dirname "$ARCHIVE_DIR")"
cp -a "$AIS_BENCH_WORK_DIR" "$ARCHIVE_DIR"
echo "Archived run: $ARCHIVE_DIR"
exit "${RUN_STATUS:-0}"
