#!/usr/bin/env python3
"""Create an isolated FP16 copy of the local BF16 checkpoint for Ascend 310P."""
import json
import shutil
import tempfile
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
import torch

src = Path(__file__).resolve().parents[1] / "models/Qwen2.5-7B-Instruct"
dst = Path(__file__).resolve().parent / "model-fp16"
if dst.exists():
    raise SystemExit(f"Refusing to overwrite existing output directory: {dst}")
index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
if not index or any(not (src / shard).is_file() for shard in set(index.values())):
    raise SystemExit("Incomplete source checkpoint")
with tempfile.TemporaryDirectory(dir=dst.parent, prefix="model-fp16-stage-") as stage:
    work = Path(stage) / "model"
    work.mkdir()
    for path in src.iterdir():
        if path.is_dir():
            continue
        target = work / path.name
        if path.suffix != ".safetensors":
            if path.name == "config.json":
                target.write_bytes(path.read_bytes())
            else:
                shutil.copyfile(path, target)

    for source in sorted(src.glob("*.safetensors")):
        target = work / source.name
        temp = work / (source.name + ".tmp")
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

    config_path = work / "config.json"
    config = json.loads(config_path.read_text())
    config["torch_dtype"] = "float16"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    work.rename(dst)
print(f"FP16 model ready: {dst}")
