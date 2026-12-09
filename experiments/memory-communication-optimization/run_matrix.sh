#!/usr/bin/env bash
set -uo pipefail
ROOT=/workspace/communication_optimization
EXP="$ROOT/experiments/memory-communication-optimization"
MODEL="$ROOT/models/DeepSeek-R1-Distill-Qwen-14B-W8A8"
BASE="${BASE:-$EXP/history/run-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG="$BASE/orchestrator.log"
mkdir -p "$BASE"
[[ ! -e "$LOG" ]] || { echo "Refusing to overwrite existing run directory: $BASE" >&2; exit 2; }
set +u
source "$ROOT/tools/setup_env.sh"
set -u
python3 "$EXP/generate_workload.py" "$MODEL" "$BASE/workload.jsonl" >"$BASE/workload_generation.log" 2>&1 || exit 10
printf 'matrix_started=%s\n' "$(date -Is)" >> "$LOG"
# Three repetitions per cell; physical NPU capacity is held at ~24 GiB free per card.
# 16 clients are used because the prior 50-client W8A8 run exceeded the reserved-memory service headroom evidence.
for cell in baseline-b8 batch-b16 prefix-b8 combined-b16-prefix; do
  case "$cell" in
    baseline-b8) batch=8; prefix=0;;
    batch-b16) batch=16; prefix=0;;
    prefix-b8) batch=8; prefix=1;;
    combined-b16-prefix) batch=16; prefix=1;;
  esac
  for rep in 1 2 3; do
    result="$BASE/$cell/r$rep"
    mkdir -p "$result"
    args=(--model "$MODEL" --result "$result" --devices 0,1 --available-gib 24 --kv-gib 4 --batch "$batch" --prefill-tokens 4096 --input-cap 384 --seq-cap 512 --output-tokens 64 --port 1025)
    if [[ $prefix == 1 ]]; then args+=(--prefix-cache); fi
    args+=(--client-args --requests 500 --min-seconds 180 --rounds 3 --concurrency 16 --input-tokens 256 --output-tokens 64 --prompts "$BASE/workload.jsonl" --label "$cell")
    printf 'start=%s cell=%s rep=%s batch=%s prefix=%s\n' "$(date -Is)" "$cell" "$rep" "$batch" "$prefix" | tee -a "$LOG"
    bash "$ROOT/experiments/memory-optimization/trial_env.sh" "${args[@]}" >"$result/runner.log" 2>&1
    rc=$?
    printf 'finish=%s cell=%s rep=%s exit=%s\n' "$(date -Is)" "$cell" "$rep" "$rc" | tee -a "$LOG"
    if [[ $rc -ne 0 ]]; then touch "$result/FAILED"; tail -100 "$result/runner.log" >> "$LOG"; fi
    sleep 15
  done
done
printf 'matrix_finished=%s\n' "$(date -Is)" >> "$LOG"
