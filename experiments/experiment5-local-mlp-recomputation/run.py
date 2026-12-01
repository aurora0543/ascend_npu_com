"""Run Qwen2.5 dense FP16 selective recomputation on two HCCL ranks."""
import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
import torch_npu


def stable_fp16_argmax(logits):
    """Resolve logits within one FP16 ULP as a tie, by lowest token ID.

    Local MLP replication can shift a rounded score by one ULP relative to
    HCCL reduction. Treating that boundary consistently prevents a numerically
    ambiguous greedy choice from changing the rest of the autoregressive run.
    The same rule is applied to every variant, including the baseline.
    """
    scores = logits[:, -1, :]
    maxima = scores.max(dim=-1, keepdim=True).values
    magnitude = maxima.float().abs().clamp_min(2.0 ** -14)
    ulp = torch.pow(2.0, torch.floor(torch.log2(magnitude)) - 10.0)
    eligible = scores.float() >= maxima.float() - ulp
    token_ids = torch.arange(scores.shape[-1], device=scores.device).expand_as(scores)
    sentinel = torch.full_like(token_ids, scores.shape[-1])
    return torch.where(eligible, token_ids, sentinel).min(dim=-1, keepdim=True).values


def replicated_mlp_forward(self, hidden):
    """Keep the TP=2 FP16 rounding boundaries while computing both shards locally."""
    partials = []
    for gate_proj, up_proj, down_proj in self.local_shards:
        partials.append(down_proj(self.act_fn(gate_proj(hidden)) * up_proj(hidden)))
    return partials[0] + partials[1]


def replicate_mlp(mlp):
    shards = torch.nn.ModuleList()
    for rank in (0, 1):
        projections = torch.nn.ModuleList()
        for name, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            original = getattr(mlp, name)
            if original.bias is not None:
                raise ValueError("Replicated Qwen MLP projections must be bias-free")
            weight = original.weight.chunk(2, dim=axis)[rank].contiguous().clone()
            projection = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                                         dtype=weight.dtype, device=weight.device)
            projection.weight = torch.nn.Parameter(weight, requires_grad=False)
            projections.append(projection)
        shards.append(projections)
    mlp.local_shards = shards
    for name in ("gate_proj", "up_proj", "down_proj"):
        delattr(mlp, name)
    mlp.forward = MethodType(replicated_mlp_forward, mlp)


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
        else:
            replicate_mlp(layer.mlp)


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layers", type=int, choices=(0, 2, 4, 8, 16), required=True)
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--prompt", default="请简要介绍张量并行。")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true", help="capture per-rank request traces after model loading")
    parser.add_argument("--profile-steps", type=int, default=16,
                        help="number of initial decode steps to profile; prefill is excluded")
    args = parser.parse_args()
    if args.tokens < 2 or int(os.environ["WORLD_SIZE"]) != 2:
        parser.error("Require two ranks and at least two output tokens")
    if args.profile_steps < 1:
        parser.error("--profile-steps must be positive")
    profile_steps = min(args.profile_steps, args.tokens - 1)
    rank = int(os.environ["LOCAL_RANK"])
    # Growing KV lengths must not cause a new static TBE compilation per token.
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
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
        # The local_shards modules hold both TP shards (full-layer weight).
        # Baseline already owns one shard, so added weight is half this total.
        replicated_weight_bytes = sum(
            parameter.numel() * parameter.element_size()
            for layer in model.model.layers[:args.layers]
            for parameter in getattr(layer.mlp, "local_shards", torch.nn.ModuleList()).parameters()) // 2
        model.to(device)
        print(f"Rank {rank}: model ready; jit_compile=False", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
        past = None
        generated = []
        token_scores = []
        profiler = None
        if args.profile:
            profiler = torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                    str(args.output / "profiler" / f"rank{rank}")),
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
                    aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone),
            )
        dist.barrier()
        started = time.monotonic()
        inference_seconds = 0.0
        decode_seconds = 0.0
        first_token_step_ms = None
        peak_prefill_allocated_bytes = None
        prefill_baseline_allocated_bytes = torch.npu.memory_allocated()
        decode_baseline_allocated_bytes = None
        torch.npu.reset_peak_memory_stats()
        for step in range(args.tokens):
            if profiler is not None and step == 1:
                profiler.start()
            step_started = time.monotonic()
            out = model(input_ids=ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            ids = stable_fp16_argmax(out.logits)
            generated.append(ids.item())
            top_values, top_ids = out.logits[:, -1].topk(8, dim=-1)
            token_scores.append(dict(token_index=step,
                                     candidates=top_ids[0].tolist(),
                                     logits=top_values[0].float().tolist()))
            step_seconds = time.monotonic() - step_started
            inference_seconds += step_seconds
            if step == 0:
                first_token_step_ms = step_seconds * 1000
                peak_prefill_allocated_bytes = torch.npu.max_memory_allocated()
            if step:
                decode_seconds += step_seconds
            if step < 3 or (step + 1) % 16 == 0 or step + 1 == args.tokens:
                print(f"Rank {rank}: token {step+1}/{args.tokens}; "
                      f"step={time.monotonic()-step_started:.3f}s; "
                      f"elapsed={time.monotonic()-started:.3f}s", flush=True)
            if step == 0:
                torch.npu.reset_peak_memory_stats()
                decode_baseline_allocated_bytes = torch.npu.memory_allocated()
                count = size = 0  # First output token belongs to prefill.
            if profiler is not None and step == profile_steps:
                print(f"Rank {rank}: exporting {profile_steps}-step decode profile", flush=True)
                profiler.step()
                profiler.stop()
                dist.barrier()
                print(f"Rank {rank}: profile export complete", flush=True)
        expected = (args.tokens - 1) * (56 - args.layers)
        if count != expected or size != expected * 7168:
            raise RuntimeError(f"Unexpected decode totals: {count} calls, {size} bytes")
        args.output.mkdir(parents=True, exist_ok=True)
        result = dict(rank=rank, replicated_layers=args.layers, decode_steps=args.tokens-1,
                      allreduce_calls=count, logical_input_bytes=size, token_ids=generated,
                      inference_seconds=inference_seconds, jit_compile=False,
                      decode_step_ms=1000 * decode_seconds / (args.tokens - 1),
                      peak_decode_allocated_bytes=torch.npu.max_memory_allocated(),
                      prefill_baseline_allocated_bytes=prefill_baseline_allocated_bytes,
                      prefill_peak_over_baseline_bytes=max(0, peak_prefill_allocated_bytes-prefill_baseline_allocated_bytes),
                      decode_baseline_allocated_bytes=decode_baseline_allocated_bytes,
                      decode_peak_over_baseline_bytes=max(0, torch.npu.max_memory_allocated()-decode_baseline_allocated_bytes),
                      peak_prefill_allocated_bytes=peak_prefill_allocated_bytes,
                      first_token_step_ms=first_token_step_ms,
                      replicated_weight_mib=replicated_weight_bytes / (1024 ** 2))
        result['top_k_scores'] = token_scores
        result['replicated_mlp_arithmetic'] = 'two local FP16 shards, then local sum'
        if args.profile:
            result['profile_steps'] = profile_steps
            result['profile_window'] = 'initial decode steps; prefill excluded'
        with (args.output / f"rank{rank}.json").open("x") as stream:
            json.dump(result, stream)
    finally:
        print(f"Rank {rank}: synchronizing before HCCL shutdown", flush=True)
        torch.npu.synchronize()
        dist.destroy_process_group()
        print(f"Rank {rank}: HCCL shutdown complete", flush=True)
        if 'model' in locals():
            del model
        if 'past' in locals():
            del past
        if 'out' in locals():
            del out
        import gc
        gc.collect()
        torch.npu.empty_cache()
        print(f"Rank {rank}: cleanup complete", flush=True)


if __name__ == "__main__":
    main()
