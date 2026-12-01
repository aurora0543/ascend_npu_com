#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT
here=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_DIR:?Set MODEL_DIR to the local FP16 checkpoint}"
test -f "$MODEL_DIR/config.json"
export ATB_ROOT=${ATB_ROOT:-/usr/local/Ascend/atb-models}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
export ATB_PROFILING_ENABLE=1 PROFILING_LEVEL=Level0
repo=$(cd "$here/../.." && pwd)
mkdir -p "$repo/results"
out="$repo/results/experiment3-dap-dual-microbatch-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
echo "Results: $out"
bash "$repo/tools/record_run_metadata.sh" "$out" experiment3
for arm in standard dap; do
    export PREFILL_ARM="$arm" PREFILL_OUTPUT="$out/$arm"
    mkdir "$PREFILL_OUTPUT"
    "$here/../../tools/with_ascend_env.sh" torchrun --standalone --nproc-per-node=2 \
        "$here/run_prefill.py" --model_path "$MODEL_DIR" --tp 2 --pp 1 \
        --max_batch_size 2 --max_input_length 16 --max_output_length 1 \
        2>&1 | tee "$PREFILL_OUTPUT/run.log"
    python3 "$here/../../tools/trace_metrics.py" "$PREFILL_OUTPUT" --expected 5
done
cmp "$out/standard/outputs.json" "$out/dap/outputs.json"
echo "Five paired outputs match."
touch "$out/COMPLETE"
bash "$repo/tools/analyze_run.sh" experiment3 "$out"
