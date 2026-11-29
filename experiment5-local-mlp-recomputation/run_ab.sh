#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the local FP16 checkpoint directory}"
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$root/results"
out=$(mktemp -d "$root/results/run-XXXXXXXX")
echo "Results: $out"
for layers in 0 2 4 8 16; do
    torchrun --standalone --nproc-per-node=2 "$root/run.py" --model "$MODEL_DIR" \
        --layers "$layers" --output "$out/layers-$layers" "$@"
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
