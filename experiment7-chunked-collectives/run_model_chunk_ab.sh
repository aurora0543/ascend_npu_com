#!/usr/bin/env bash
# Run after building the patched MindIE-LLM 3.1.0 model libraries.
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
installed=${INSTALLED_ATB_MODELS:-/usr/local/Ascend/atb-models}
built=${BUILT_ATB_MODELS:?set BUILT_ATB_MODELS to the absolute output/atb_models path}
model=${MODEL_DIR:-$repo/models/Qwen2.5-7B-Instruct}
test -f "$built/lib/libatb_speed_torch.so"
test -d "$installed/atb_llm"
test -f "$model/config.json"
mkdir -p "$repo/experiment7-chunked-collectives/results"
run=$(mktemp -d "$repo/experiment7-chunked-collectives/results/chunk2.XXXXXX")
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
source "$overlay/set_env.sh"
export ATB_ROOT="$overlay" FLASH_COMM_FORCE=0 ATB_LLM_LCOC_ENABLE=0
export MINDIE_LOG_LEVEL=INFO MINDIE_LOG_TO_STDOUT=1
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
for mode in 0 1; do
    export QWEN_TP_CHUNK2=$mode
    log="$run/mode-$mode.log"
    torchrun --standalone --nnodes=1 --nproc-per-node=2 \
        "$repo/experiment2-collective-fusion/run_qwen_flashcomm.py" \
        --model_path "$model" --tp 2 --pp 1 --max_batch_size 1 \
        --max_input_length 2048 --max_output_length 16 >"$log" 2>&1 || {
            tail -40 "$log" >&2
            exit 1
        }
    grep -Fq "QWEN_TP_ATTENTION requested=$mode" "$log" || { echo "Missing patched graph marker: $log" >&2; exit 1; }
    grep -F 'RESULT_FLASHCOMM' "$log"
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
    records = re.findall(r"RESULT_FLASHCOMM force=0 seconds=[\d.]+ tokens=(.*?) text=(.+)$", log, re.M)
    if len(records) != 1:
        sys.exit(f"Invalid rank-0 result for mode {mode}")
    counts, texts = records[0]
    outputs.append((counts, ast.literal_eval(texts)))
if outputs[0] != outputs[1]:
    sys.exit("Output text or generated token count differs")
print("Both ranks built chunk2; smoke prompt text and token count match.")
PY
