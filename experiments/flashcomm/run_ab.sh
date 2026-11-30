#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$here/run_ab.sh" ]]; then
    exec python3 "$repo/tools/guard_run.py" "$here/run_ab.sh" "$@"
fi
unset ASCEND_GUARDED_SCRIPT
: "${MODEL_DIR:?Set MODEL_DIR to the local FP16 checkpoint}"
test -f "$MODEL_DIR/config.json"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
export ATB_PROFILING_ENABLE=1 PROFILING_LEVEL=Level0
export ATB_LLM_LCOC_ENABLE=0
mkdir -p "$repo/results"
run="$repo/results/flashcomm-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run"
echo "Raw results: $run"
bash "$repo/tools/record_run_metadata.sh" "$run" flashcomm
for arm in off on; do
    export FLASH_COMM_FORCE=0
    [[ "$arm" != on ]] || export FLASH_COMM_FORCE=1
    export PROFILING_FILEPATH="$run/$arm"
    mkdir "$PROFILING_FILEPATH"
    log="$PROFILING_FILEPATH/run.log"
    bash "$repo/tools/with_ascend_env.sh" torchrun --standalone --nproc-per-node=2 \
        "$here/run_qwen_flashcomm.py" --model_path "$MODEL_DIR" --tp 2 --pp 1 \
        --max_batch_size 1 --max_input_length 2048 --max_output_length 16 >"$log" 2>&1 || {
        tail -80 "$log" >&2
        exit 1
    }
    for rank in 0 1; do
        active=False
        [[ "$arm" != on ]] || active=True
        grep -Fq "FLASHCOMM_ACTIVE rank=$rank active=$active prefill=True" "$log" || {
            echo "FlashComm state unconfirmed for rank $rank: $log" >&2
            exit 1
        }
    done
    grep 'RESULT_FLASHCOMM' "$log" | sed -E 's/^.* tokens=/tokens=/' >"$PROFILING_FILEPATH/output.txt"
    python3 "$repo/tools/trace_metrics.py" "$PROFILING_FILEPATH" --expected 1
done
cmp "$run/off/output.txt" "$run/on/output.txt"
touch "$run/COMPLETE"
bash "$repo/tools/analyze_run.sh" flashcomm "$run"
