#!/usr/bin/env bash
set -Eeo pipefail
echo 'Experiment cancelled by user: focus is multi-card weight-loading capacity.' >&2
exit 2
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
PATCH_EVIDENCE="$ROOT_DIR/results/memory-verified/c8-python-order"
restore() {
  python3 experiments/memory-optimization/patch_c8_order.py restore --evidence "$PATCH_EVIDENCE"
}
python3 experiments/memory-optimization/patch_c8_order.py apply --evidence "$PATCH_EVIDENCE"
trap restore EXIT
bash experiments/memory-optimization/trial_env.sh \
  --model models/DeepSeek-R1-Distill-Qwen-14B-W8A8C8 \
  --result results/memory-verified/single-w8a8c8-order-fixed \
  --available-gib 24 --kv-gib 1 --batch 4 --startup-timeout 240 \
  --client-args --requests 4 --concurrency 1 --input-tokens 256 --output-tokens 32
