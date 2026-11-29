#!/usr/bin/env bash
# Reproduce the real Qwen separate-vs-native-batch communication A/B.
set -Eeuo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_DIR=${MODEL_DIR:-$ROOT_DIR/models/Qwen2.5-7B-Instruct}
RESULT_DIR=${RESULT_DIR:-$ROOT_DIR/experiment2-collective-fusion/results/$(date -u +%Y%m%dT%H%M%SZ)}
MAX_OUTPUT_LENGTH=${MAX_OUTPUT_LENGTH:-16}
ROUNDS=${BATCH_CONTROL_ROUNDS:-3}
PROFILE=${ATB_PROFILING_ENABLE:-0}

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
    echo "Missing model config: $MODEL_DIR/config.json (set MODEL_DIR)" >&2
    exit 2
fi
mkdir -p "$RESULT_DIR"
export ATB_ROOT=${ATB_ROOT:-/usr/local/Ascend/atb-models}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
export BIND_CPU=${BIND_CPU:-0} RESERVED_MEMORY_GB=${RESERVED_MEMORY_GB:-3}
export BATCH_CONTROL_ROUNDS="$ROUNDS" ATB_PROFILING_ENABLE="$PROFILE"
if [[ "$PROFILE" == "1" ]]; then
    export PROFILING_LEVEL=${PROFILING_LEVEL:-Level0}
    export PROFILING_FILEPATH=${PROFILING_FILEPATH:-$RESULT_DIR/profiler}
fi

log="$RESULT_DIR/run.log"
if "$ROOT_DIR/tools/with_ascend_env.sh" torchrun --standalone --nproc-per-node=2 \
    "$ROOT_DIR/experiment2-collective-fusion/run_batch_control.py" \
    --model_path "$MODEL_DIR" --tp 2 --pp 1 --max_batch_size 2 \
    --max_input_length 128 --max_output_length "$MAX_OUTPUT_LENGTH" >"$log" 2>&1; then
    grep 'BATCH_CONTROL' "$log"
    if [[ "$PROFILE" == 1 ]]; then
        python3 "$ROOT_DIR/tools/trace_metrics.py" "$PROFILING_FILEPATH" --expected "$((6 * ROUNDS))"
    fi
    echo "Full log: $log"
else
    tail -80 "$log" >&2
    exit 1
fi
