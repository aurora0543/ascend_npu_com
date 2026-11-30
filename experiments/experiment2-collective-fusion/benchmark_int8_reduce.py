#!/usr/bin/env python3
"""Compare FP16 HCCL AllReduce with fixed-scale INT8 communication compression."""

import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=1 << 20)
    parser.add_argument("--scale", type=float, default=0.001,
                        help="fixed dequantization scale per int8 level")
    parser.add_argument("--input-bound", type=float, default=0.05,
                        help="uniform local input range [-bound, bound]")
    parser.add_argument("--max-relative-rmse", type=float, default=0.02)
    parser.add_argument("--max-abs-error", type=float, default=0.002)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl")
    world = dist.get_world_size()
    if world != 2:
        raise RuntimeError(f"Expected 2 ranks, got {world}")
    if args.scale * 127 < world * args.input_bound:
        raise ValueError("scale may overflow the INT8 cross-rank sum; increase --scale")

    generator = torch.Generator(device="cpu").manual_seed(1234 + rank)
    local_cpu = (torch.rand(args.elements, generator=generator) * 2 - 1) * args.input_bound
    local = local_cpu.to(device="npu", dtype=torch.float16)
    fp16_input = local.clone()
    fp16_buffer = torch.empty_like(fp16_input)
    int8_buffer = torch.empty(local.shape, device="npu", dtype=torch.int8)
    fp16_sizes = torch.tensor([fp16_buffer.numel() * fp16_buffer.element_size()], device="npu", dtype=torch.int64)
    int8_sizes = torch.tensor([int8_buffer.numel() * int8_buffer.element_size()], device="npu", dtype=torch.int64)

    def measure(tensor, dtype_label):
        samples = []
        for iteration in range(args.warmup + args.iterations):
            if dtype_label == "fp16":
                tensor.copy_(fp16_input)
            else:
                tensor.copy_(torch.clamp(torch.round(local.float() / args.scale), -127, 127).to(torch.int8))
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.npu.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if iteration >= args.warmup:
                samples.append(elapsed)
        gathered = [None] * world
        dist.all_gather_object(gathered, samples)
        if rank == 0:
            per_iteration = [statistics.median(pair) for pair in zip(*gathered)]
            return statistics.median(per_iteration)
        return None

    fp16_ms = measure(fp16_buffer, "fp16")
    int8_ms = measure(int8_buffer, "int8")
    quantized = int8_buffer.float() * args.scale
    # Recompute exact reference from local inputs using the same collective.
    reference = local.clone()
    dist.all_reduce(reference, op=dist.ReduceOp.SUM)
    error = (quantized - reference.float()).abs()
    local_stats = (error.max().item(), error.square().mean().item(),
                   reference.float().square().mean().item())
    gathered_stats = [None] * world
    dist.all_gather_object(gathered_stats, local_stats)
    if rank == 0:
        max_abs_error = max(values[0] for values in gathered_stats)
        rmse = (sum(values[1] for values in gathered_stats) / world) ** 0.5
        signal_rms = (sum(values[2] for values in gathered_stats) / world) ** 0.5
        relative_rmse = rmse / signal_rms
        precision_pass = max_abs_error <= args.max_abs_error and relative_rmse <= args.max_relative_rmse
        print("RESULT " + json.dumps({
            "elements_per_rank": args.elements,
            "fp16_bytes_per_rank": int(fp16_sizes.item()),
            "int8_bytes_per_rank": int(int8_sizes.item()),
            "communication_payload_reduction_percent": 50.0,
            "scale": args.scale,
            "input_bound": args.input_bound,
            "fp16_allreduce_median_ms": fp16_ms,
            "int8_allreduce_median_ms": int8_ms,
            "max_abs_error": max_abs_error,
            "rmse": rmse,
            "relative_rmse": relative_rmse,
            "precision_thresholds": {"max_abs_error": args.max_abs_error,
                                     "max_relative_rmse": args.max_relative_rmse},
            "precision_pass": precision_pass,
        }, sort_keys=True), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
