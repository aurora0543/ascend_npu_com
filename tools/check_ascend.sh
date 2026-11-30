#!/usr/bin/env bash
# Check the selected checkpoint and the current shell before allocating a run.
set -Eeuo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the FP16 checkpoint directory}"
for command in python3 torchrun npu-smi timeout; do
    command -v "$command" >/dev/null || { echo "Missing command: $command" >&2; exit 2; }
done
timeout --version | sed -n '1p'
timeout --foreground -k 2 15 npu-smi info
timeout --foreground -k 2 60 python3 - "$MODEL_DIR" <<'PY'
import json
import sys
from pathlib import Path

import torch
import torch_npu

model = Path(sys.argv[1]).resolve()
config = json.loads((model / "config.json").read_text())
weights = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
if not weights:
    raise SystemExit(f"Empty checkpoint index at {model}")
missing = [name for name in sorted(set(weights.values())) if not (model / name).is_file()]
if missing:
    raise SystemExit(f"Missing checkpoint shards at {model}: {missing}")
if config.get("torch_dtype") != "float16":
    raise SystemExit(f"{model}/config.json must declare torch_dtype=float16")
devices = torch.npu.device_count()
if devices != 2:
    raise SystemExit(f"Expected exactly two visible NPUs, found {devices}")
print(f"Model: {model}; torch {torch.__version__}; torch_npu {torch_npu.__version__}; devices {devices}")
PY
