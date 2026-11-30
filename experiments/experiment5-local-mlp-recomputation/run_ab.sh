#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the local FP16 checkpoint directory}"
root=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$root/../.." && pwd)
command -v msprof >/dev/null || { echo "msprof missing; source tools/setup_env.sh" >&2; exit 2; }
mkdir -p "$repo/results"
out="$repo/results/experiment5-local-mlp-recomputation-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
echo "Results: $out"
bash "$repo/tools/record_run_metadata.sh" "$out" experiment5
{
    printf 'script_arguments='
    printf '%q ' "$@"
    printf '\n'
} >> "$out/run_metadata.txt"
for layers in 0 2 4 8 16; do
    mkdir -p "$out/layers-$layers/msprof"
    log="$out/layers-$layers/run.log"
    msprof --output="$out/layers-$layers/msprof" --hccl=on --task-time=on \
        torchrun --standalone --nproc-per-node=2 "$root/run.py" --model "$MODEL_DIR" \
        --layers "$layers" --output "$out/layers-$layers" "$@" >"$log" 2>&1 || {
        tail -80 "$log" >&2
        exit 1
    }
done
python3 - "$out" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
baseline = json.loads((root / "layers-0/rank0.json").read_text())["token_ids"]
for layers in (0, 2, 4, 8, 16):
    for rank in (0, 1):
        path = root / f"layers-{layers}/rank{rank}.json"
        row = json.loads(path.read_text())
        print(path.relative_to(root), row["allreduce_calls"] / row["decode_steps"],
              "AllReduce/token,", row["logical_input_bytes"] / row["decode_steps"], "B/token")
        if row["token_ids"] != baseline:
            raise SystemExit(f"Generated sequence differs: {path}")
PY
touch "$out/COMPLETE"
echo "Raw results: $out"
