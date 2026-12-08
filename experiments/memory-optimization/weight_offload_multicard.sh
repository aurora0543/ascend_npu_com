#!/usr/bin/env bash
set -eo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
mkdir -p results/memory-methods
exec 9>results/.ais-bench-50.lock
flock -n 9 || { echo 'An active NPU trial holds the lock' >&2; exit 2; }
# Established Accelerate offload, no claim of TP. 2 NPUs + CPU weights.
TE_PARALLEL_COMPILER=2 bash experiments/memory-optimization/env_command.sh \
 python3 -u experiments/memory-optimization/transformers_offload.py \
 --model models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
 --result results/memory-methods/offload-multicard \
 --devices 0,1 --available-gib 13 --resident-gib 9 \
 --requests 2 --output-tokens 16 --warmup-tokens 2 \
 --prompt 'Return only the numeric answer to 2 + 3.'
