#!/usr/bin/env bash
# Fixed physical device count/capacity; explicitly separate loading capacity from quality.
set -Eeo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
RUN_ROOT=${RUN_ROOT:-results/memory-dual-verified}
mkdir -p "$RUN_ROOT"
run_trial() {
  local name=$1
  shift
  echo "Starting $name $(date -u +%FT%TZ)"
  bash experiments/memory-optimization/trial_env.sh \
    --devices 0,1 --available-gib 13 --kv-gib 1 --batch 4 \
    --seq-cap 1536 --input-cap 384 --prefill-tokens 512 --output-tokens 1024 \
    --result "$RUN_ROOT/$name" "$@" >"$RUN_ROOT/$name.driver.log" 2>&1
  local trial_status=$?
  echo "Finished $name exit=$trial_status $(date -u +%FT%TZ)"
  return "$trial_status"
}
# An expected baseline failure must never prevent the optimized trial being attempted.
run_trial fp16-tp2-13gib --model models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
  --client-args --requests 8 --concurrency 1 --input-tokens 256 --output-tokens 64 || true
run_trial w8a8-tp2-13gib --model models/DeepSeek-R1-Distill-Qwen-14B-W8A8 \
  --client-args --plan "$ROOT_DIR/results/memory-dual-verified/quant_plan.json"
