#!/usr/bin/env bash
set -eo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
for MODEL in FP16 W8A8; do
 bash experiments/memory-optimization/trial_env.sh \
  --devices 0,1 --available-gib 0 --kv-gib 1 --batch 1 \
  --seq-cap 4608 --input-cap 384 --prefill-tokens 512 --output-tokens 4096 \
  --model "models/DeepSeek-R1-Distill-Qwen-14B-$MODEL" \
  --result "results/memory-methods/quality_completion/$MODEL" \
  --client-args --label completion --prompts "$ROOT_DIR/results/memory-methods/quality_completion/prompts.jsonl" \
  --requests 2 --concurrency 1 --output-tokens 4096 --warmup 1 \
  >"results/memory-methods/quality_completion/$MODEL.driver.txt" 2>&1
done
