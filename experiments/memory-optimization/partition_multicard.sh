#!/usr/bin/env bash
set -eo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
mkdir -p results/memory-methods
exec 9>results/.ais-bench-50.lock
flock -n 9 || { echo 'An active NPU trial holds the lock' >&2; exit 2; }
for PARTITION in equal aware; do
 TE_PARALLEL_COMPILER=2 bash experiments/memory-optimization/env_command.sh \
 python3 -u experiments/memory-optimization/transformers_offload.py \
 --model models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
 --result "results/memory-methods/partition-v2-$PARTITION" \
 --devices 0,1 --available-gib-list 10,27 --resident-gib-list 8,24 \
 --partition "$PARTITION" --requests 1 --output-tokens 16 --warmup-tokens 2 --answer-only \
 --prompt 'Return only the numeric answer to 2 + 3.' \
 >"results/memory-methods/partition-v2-$PARTITION.driver.txt" 2>&1 || true
done
