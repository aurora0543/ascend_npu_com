#!/usr/bin/env bash
# A fixed sequence with separate result folders and resumable completed stages.
set -Eeo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT_DIR"
mkdir -p results/memory-verified
run_stage() {
  local name=$1
  shift
  if python3 - "$name" <<'PY'
import json,sys
from pathlib import Path
p=Path('results/memory-verified')/sys.argv[1]/'status.json'
raise SystemExit(0 if p.exists() and json.loads(p.read_text()).get('status')=='complete' else 1)
PY
  then echo "Already complete: $name"; return 0; fi
  echo "Starting $name at $(date -u +%FT%TZ)"
  bash experiments/memory-optimization/trial_env.sh \
    --model "$1" --result "results/memory-verified/$name" "${@:2}" \
    >"results/memory-verified/$name.driver.log" 2>&1
  local status=$?
  echo "Finished $name: $status at $(date -u +%FT%TZ)"
  return "$status"
}
# Historical single-card sequence. User stopped expansion after round 3.
# No automatic re-run: use dual_card_sequence.sh for the current research goal.
if [[ ${ALLOW_HISTORICAL_SINGLE_CARD:-0} != 1 ]]; then
  echo 'Single-card expansion disabled by user; use dual-card sequence.' >&2
  exit 2
fi
run_stage single-w8a8-stable8 models/DeepSeek-R1-Distill-Qwen-14B-W8A8 \
  --available-gib 24 --kv-gib 1 --batch 8 --seq-cap 768 --input-cap 384 --output-tokens 256 \
  --client-args --plan "$ROOT_DIR/results/memory-verified/quant_plan.json"
run_stage fp16-quality-reference models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
  --available-gib 0 --kv-gib 1 --batch 8 --seq-cap 768 --input-cap 384 --output-tokens 256 \
  --client-args --plan "$ROOT_DIR/results/memory-verified/fp16_quality_plan.json"
python3 experiments/memory-optimization/evaluate_quality.py \
  --baseline results/memory-verified/fp16-quality-reference/gsm8k16_r01_requests.jsonl \
  --candidate results/memory-verified/single-w8a8-stable8/gsm8k16_r01_requests.jsonl \
  --output results/memory-verified/quality_comparison.json
python3 experiments/memory-optimization/evaluate_performance.py \
  results/memory-verified/single-w8a8-stable8 \
  --output results/memory-verified/stable8_evaluation.json
