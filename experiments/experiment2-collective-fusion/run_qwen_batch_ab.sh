#!/usr/bin/env bash
# Reproduce the real Qwen separate-vs-native-batch communication A/B.
set -Eeuo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODEL_DIR=${MODEL_DIR:-$ROOT_DIR/models/Qwen2.5-7B-Instruct}
RESULT_DIR=${RESULT_DIR:-$ROOT_DIR/results/experiment2-collective-fusion-$(date -u +%Y%m%dT%H%M%SZ)}
MAX_OUTPUT_LENGTH=${MAX_OUTPUT_LENGTH:-16}
ROUNDS=${BATCH_CONTROL_ROUNDS:-5}
PROFILE=${ATB_PROFILING_ENABLE:-1}

[[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || { echo "BATCH_CONTROL_ROUNDS must be positive" >&2; exit 2; }
[[ "$PROFILE" == 0 || "$PROFILE" == 1 ]] || { echo "ATB_PROFILING_ENABLE must be 0 or 1" >&2; exit 2; }
if [[ ! -f "$MODEL_DIR/config.json" ]]; then
    echo "Missing model config: $MODEL_DIR/config.json (set MODEL_DIR)" >&2
    exit 2
fi
mkdir -p "$(dirname "$RESULT_DIR")"
mkdir "$RESULT_DIR"
RESULT_DIR=$(cd "$RESULT_DIR" && pwd -P)
echo "Raw results: $RESULT_DIR"
export ATB_ROOT=${ATB_ROOT:-/usr/local/Ascend/atb-models}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
export BIND_CPU=${BIND_CPU:-0} RESERVED_MEMORY_GB=${RESERVED_MEMORY_GB:-3}
export BATCH_CONTROL_ROUNDS="$ROUNDS" ATB_PROFILING_ENABLE="$PROFILE"
if [[ "$PROFILE" == "1" ]]; then
    export PROFILING_LEVEL=${PROFILING_LEVEL:-Level0}
    export PROFILING_FILEPATH=$RESULT_DIR/profiler
fi
bash "$ROOT_DIR/tools/record_run_metadata.sh" "$RESULT_DIR" experiment2
printf 'resolved_parameters=MODEL_DIR=%s MAX_OUTPUT_LENGTH=%s ROUNDS=%s PROFILE=%s\n' \
    "$MODEL_DIR" "$MAX_OUTPUT_LENGTH" "$ROUNDS" "$PROFILE" >> "$RESULT_DIR/run_metadata.txt"

log="$RESULT_DIR/run.log"
if torchrun --standalone --nproc-per-node=2 \
    "$ROOT_DIR/experiments/experiment2-collective-fusion/run_batch_control.py" \
    --model_path "$MODEL_DIR" --tp 2 --pp 1 --max_batch_size 2 \
    --max_input_length 128 --max_output_length "$MAX_OUTPUT_LENGTH" >"$log" 2>&1; then
    grep -E 'BATCH_CONTROL|BATCH_COST' "$log"
    echo "Full log: $log"
else
    tail -80 "$log" >&2
    exit 1
fi
if [[ "$PROFILE" == 1 ]]; then
    touch "$RESULT_DIR/COMPLETE"
    bash "$ROOT_DIR/tools/analyze_run.sh" experiment2 "$RESULT_DIR"
fi
