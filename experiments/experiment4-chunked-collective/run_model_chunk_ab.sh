#!/usr/bin/env bash
# Run after building the patched MindIE-LLM 3.1.0 model libraries.
set -eo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT
repo=$(cd "$(dirname "$0")/../.." && pwd)
installed=${INSTALLED_ATB_MODELS:-/usr/local/Ascend/atb-models}
built=${BUILT_ATB_MODELS:?set BUILT_ATB_MODELS to the absolute output/atb_models path}
model=${MODEL_DIR:-$repo/models/Qwen2.5-7B-Instruct}
test -f "$built/lib/libatb_speed_torch.so"
test -d "$installed/atb_llm"
test -f "$model/config.json"
installed=$(cd "$installed" && pwd -P)
built=$(cd "$built" && pwd -P)
mkdir -p "$repo/results"
run="$repo/results/experiment4-chunked-collective-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run"
echo "Results: $run"
# Keep installed Python, config and kernels available alongside the new libraries.
overlay="$run/atb_models"
mkdir -p "$overlay/lib"
for entry in "$installed"/*; do
    name=$(basename "$entry")
    [[ "$name" == lib || "$name" == set_env.sh ]] || ln -s "$entry" "$overlay/$name"
done
cp "$built/set_env.sh" "$overlay/set_env.sh"
for entry in "$built/lib"/* "$installed/lib"/*; do
    dest="$overlay/lib/$(basename "$entry")"
    [[ -e "$dest" || -L "$dest" ]] || ln -s "$entry" "$dest"
done
source "${CANN_ENV:-/usr/local/Ascend/cann-9.0.1/set_env.sh}"
source "${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}"
source "$overlay/set_env.sh"
export ATB_ROOT="$overlay" FLASH_COMM_FORCE=0 ATB_LLM_LCOC_ENABLE=0
export MINDIE_LOG_LEVEL=INFO MINDIE_LOG_TO_STDOUT=1
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
bash "$repo/tools/record_run_metadata.sh" "$run" experiment4
printf 'BUILT_ATB_MODELS=%s\n' "$built" >> "$run/run_metadata.txt"
for mode in 0 1; do
    export QWEN_TP_CHUNK2=$mode
    log="$run/mode-$mode.log"
    export ATB_PROFILING_ENABLE=1 PROFILING_LEVEL=Level0 PROFILING_FILEPATH="$run/mode-$mode"
    torchrun --standalone --nnodes=1 --nproc-per-node=2 \
        "$repo/experiments/experiment4-chunked-collective/run_profiled_request.py" \
        --model_path "$model" --tp 2 --pp 1 --max_batch_size 1 \
        --max_input_length 2048 --max_output_length 16 >"$log" 2>&1 || {
            tail -40 "$log" >&2
            exit 1
        }
    grep -Fq "QWEN_TP_ATTENTION requested=$mode" "$log" || { echo "Missing patched graph marker: $log" >&2; exit 1; }
    python3 "$repo/tools/trace_metrics.py" "$PROFILING_FILEPATH" --expected 1
    grep -F 'PROFILE_RESULT'  "$log"
done
if grep -Fq 'QWEN_TP_CHUNK2 built' "$run/mode-0.log"; then
    echo "Unexpected baseline graph" >&2
    exit 1
fi
for rank in 0 1; do
    grep -Fq "QWEN_TP_CHUNK2 built split/reduce/reduce/concat rank=$rank" "$run/mode-1.log" || {
        echo "Chunk graph not confirmed for rank $rank" >&2
        exit 1
    }
done
python3 - "$run" <<'PY'
import ast
import re
import sys
from pathlib import Path

outputs = []
for mode in (0, 1):
    log = (Path(sys.argv[1]) / f"mode-{mode}.log").read_text(errors="replace")
    records = re.findall(r"GENERATED_TOKEN_IDS=(.+)$", log, re.M)
    if len(records) != 1:
        sys.exit(f"Invalid rank-0 result for mode {mode}")
    outputs.append(ast.literal_eval(records[0]))
if outputs[0] != outputs[1]:
    sys.exit("Output text or generated token count differs")
print("Both ranks built chunk2; smoke prompt text and token count match.")
PY
touch "$run/COMPLETE"
bash "$repo/tools/analyze_run.sh" experiment4 "$run"
