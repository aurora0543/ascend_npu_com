#!/usr/bin/env bash
set -eo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
exec 9>results/.ais-bench-50.lock
flock -n 9 || { echo 'An active NPU trial holds the lock' >&2; exit 2; }
for MODE in baseline optimized; do
 EXTRA=(--partition equal)
 if [[ "$MODE" == optimized ]]; then EXTRA=(--partition auto); fi
 TE_PARALLEL_COMPILER=2 bash experiments/memory-optimization/env_command.sh \
 python3 -u experiments/memory-optimization/transformers_offload.py \
 --model models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
 --result "results/memory-methods/offload-paired-$MODE" \
 --devices 0,1 --available-gib 13 --resident-gib 9 \
 "${EXTRA[@]}" --requests 1 --output-tokens 32 --warmup-tokens 2 --answer-only \
 --prompt 'Return only the numeric answer to 2 + 3.' \
 >"results/memory-methods/offload-paired-$MODE.driver.txt" 2>&1 || true
done
