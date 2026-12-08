#!/usr/bin/env bash
set -Eeo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
# Run only after dual_card_sequence.sh exits and releases the service lock.
bash experiments/memory-optimization/trial_env.sh \
  --devices 0,1 --available-gib 0 --kv-gib 1 --batch 4 \
  --seq-cap 1536 --input-cap 384 --prefill-tokens 512 --output-tokens 1024 \
  --model models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
  --result results/memory-dual-verified/fp16-quality-reference \
  --client-args --plan "$ROOT_DIR/results/memory-dual-verified/fp16_quality_plan.json" \
  >results/memory-dual-verified/fp16-quality-reference.driver.log 2>&1
python3 experiments/memory-optimization/evaluate_quality.py \
  --baseline results/memory-dual-verified/fp16-quality-reference/gsm8k16_r01_requests.jsonl \
  --candidate results/memory-dual-verified/w8a8-tp2-13gib/gsm8k16_r01_requests.jsonl \
  --output results/memory-dual-verified/quality_comparison.json
TE_PARALLEL_COMPILER=2 bash experiments/memory-optimization/env_command.sh \
  python3 -u experiments/memory-optimization/transformers_offload.py \
  --model models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
  --result results/memory-dual-verified/transformers-offload-twocard \
  --devices 0,1 --available-gib 13 --resident-gib 9 \
  --requests 1 --output-tokens 32 \
  --prompt 'Return only the numeric answer to 2 + 3.' \
  >results/memory-dual-verified/transformers-offload-twocard.driver.log 2>&1
