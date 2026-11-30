#!/usr/bin/env python3
"""Create a separate FP16 copy of a sharded Qwen checkpoint on CPU."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=here.parent / "models/Qwen2.5-7B-Instruct")
    parser.add_argument("--output", type=Path, default=here / "model-fp16")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or source in output.parents:
        parser.error(f"Output must be a new directory outside the source: {output}")

    config = json.loads((source / "config.json").read_text())
    index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = defaultdict(set)
    for name, filename in index["weight_map"].items():
        shards[filename].add(name)
    if not shards or {path.name for path in source.glob("*.safetensors")} != set(shards):
        parser.error("Safetensors shards on disk do not match the checkpoint index")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".convert-fp16-", dir=output.parent) as temporary:
        pending = Path(temporary) / "model"
        pending.mkdir()
        for path in source.iterdir():
            if path.is_file() and path.suffix != ".safetensors" and not path.name.startswith("."):
                copy2(path, pending / path.name)

        for filename, expected_keys in sorted(shards.items()):
            tensors = {}
            with safe_open(source / filename, framework="pt", device="cpu") as shard:
                if set(shard.keys()) != expected_keys:
                    raise ValueError(f"Tensor names do not match the index in {filename}")
                for key in shard.keys():
                    tensor = shard.get_tensor(key)
                    if tensor.dtype not in (torch.bfloat16, torch.float16):
                        raise ValueError(f"Unexpected dtype for {key}: {tensor.dtype}")
                    tensors[key] = tensor.to(torch.float16)
                save_file(tensors, pending / filename, metadata=shard.metadata())
            del tensors
            print(f"Prepared {filename}", flush=True)

        config["torch_dtype"] = "float16"
        if "dtype" in config:
            config["dtype"] = "float16"
        (pending / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        pending.rename(output)
    print(f"FP16 model ready: {output}")


if __name__ == "__main__":
    main()
