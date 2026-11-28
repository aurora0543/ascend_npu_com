#!/usr/bin/env python3
"""Create an isolated FP16 copy of the local BF16 checkpoint for Ascend 310P."""
import json
import os
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
import torch

src = Path(__file__).resolve().parents[1] / "models/Qwen2.5-7B-Instruct"
dst = Path(__file__).resolve().parent / "model-fp16"
if dst.exists():
    raise SystemExit(f"Refusing to overwrite existing output directory: {dst}")
dst.mkdir()
for path in src.iterdir():
    if path.is_dir():
        continue
    target = dst / path.name
    if path.suffix != ".safetensors":
        if path.name == "config.json":
            target.write_bytes(path.read_bytes())
        else:
            os.link(path, target)

for source in sorted(src.glob("*.safetensors")):
    target = dst / source.name
    temp = dst / (source.name + ".tmp")
    tensors = {}
    metadata = None
    with safe_open(source, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            tensors[key] = tensor.to(torch.float16) if tensor.dtype == torch.bfloat16 else tensor
    save_file(tensors, temp, metadata=metadata)
    temp.replace(target)
    print(f"converted {source.name}", flush=True)

config_path = dst / "config.json"
config = json.loads(config_path.read_text())
config["torch_dtype"] = "float16"
config_path.write_text(json.dumps(config, indent=2) + "\n")
print(f"FP16 model ready: {dst}")
