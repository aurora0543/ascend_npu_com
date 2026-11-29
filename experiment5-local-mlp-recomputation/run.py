"""Run Qwen2.5 dense FP16 selective recomputation on two HCCL ranks."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer


def shard(linear, axis, rank):
    """Keep one contiguous half of a projection on the CPU before NPU transfer."""
    weight = linear.weight.chunk(2, dim=axis)[rank].contiguous().clone()
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    linear.out_features, linear.in_features = weight.shape
    if linear.bias is not None:
        if axis == 1:
            raise ValueError("Row-parallel output must be bias-free")
        bias = linear.bias.chunk(2)[rank].clone()
        linear.bias = torch.nn.Parameter(bias, requires_grad=False)


def partition(model, rank, replicated, reduce_output):
    cfg = model.config
    if (cfg.model_type, cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size,
        cfg.num_attention_heads, cfg.num_key_value_heads) != ("qwen2", 28, 3584, 18944, 28, 4):
        raise ValueError("Expected dense Qwen2.5-7B-Instruct")
    for index, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
            shard(proj, 0, rank)
        attn.num_heads //= 2
        attn.num_key_value_heads //= 2
        attn.hidden_size //= 2
        shard(attn.o_proj, 1, rank)
        attn.o_proj.register_forward_hook(reduce_output)
        if index >= replicated:
            shard(layer.mlp.gate_proj, 0, rank)
            shard(layer.mlp.up_proj, 0, rank)
            shard(layer.mlp.down_proj, 1, rank)
            layer.mlp.down_proj.register_forward_hook(reduce_output)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layers", type=int, choices=(0, 2, 4, 8, 16), required=True)
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--prompt", default="请简要介绍张量并行。")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tokens < 2 or int(os.environ["WORLD_SIZE"]) != 2:
        parser.error("Require two ranks and at least two output tokens")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    count = size = 0

    def reduce_output(module, inputs, output):
        nonlocal count, size
        dist.all_reduce(output)
        count += 1
        size += output.numel() * output.element_size()
        return output

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True,
            attn_implementation="eager", local_files_only=True).eval()
        partition(model, rank, args.layers, reduce_output)
        model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
        past = None
        generated = []
        for step in range(args.tokens):
            out = model(input_ids=ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(ids.item())
            if step == 0:
                count = size = 0  # First output token belongs to prefill.
        expected = (args.tokens - 1) * (56 - args.layers)
        if count != expected or size != expected * 7168:
            raise RuntimeError(f"Unexpected decode totals: {count} calls, {size} bytes")
        args.output.mkdir(parents=True, exist_ok=True)
        result = dict(rank=rank, replicated_layers=args.layers, decode_steps=args.tokens-1,
                      allreduce_calls=count, logical_input_bytes=size, token_ids=generated)
        with (args.output / f"rank{rank}.json").open("x") as stream:
            json.dump(result, stream)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
