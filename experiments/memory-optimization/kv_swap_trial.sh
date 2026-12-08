#!/usr/bin/env bash
set -Eeo pipefail
echo 'Experiment cancelled by user: focus is multi-card weight-loading capacity.' >&2
exit 2
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
MINDIE_LOG_LEVEL=DEBUG MINDIE_LOG_TO_STDOUT=1 bash experiments/memory-optimization/trial_env.sh \
  --model models/DeepSeek-R1-Distill-Qwen-14B-W8A8 \
  --result results/memory-verified/single-w8a8-kvswap \
  --available-gib 24 --kv-gib 1 --cpu-kv-gib 2 --preempt 2 \
  --batch 16 --seq-cap 1536 --input-cap 1152 --prefill-tokens 1152 --output-tokens 128 \
  --client-args --requests 32 --concurrency 16 --input-tokens 1024 --output-tokens 128
