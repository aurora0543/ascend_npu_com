#!/usr/bin/env python3
"""Two-rank HCCL proxy: fuse two independent AllReduce calls by packing them."""

import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements-per-tensor", default="1024,16384,262144",
                        help="comma-separated FP16 element counts for each of two tensors")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl")
    world = dist.get_world_size()
    if world != 2:
        raise RuntimeError(f"Expected 2 ranks, got {world}")

    # torchrun passes identical CLI arguments to every rank; avoid object collectives
    # so the benchmark only exercises the tensor HCCL path under test.
    sizes = [int(v) for v in args.elements_per_tensor.split(",") if v]

    results = []
    for elements in sizes:
        inputs = [torch.full((elements,), (rank + 1) * k, dtype=torch.float16, device="npu")
                  for k in (1, 2)]
        expected = [torch.full_like(t, 3 * k) for k, t in enumerate(inputs, 1)]

        def reset():
            for k, tensor in enumerate(inputs, 1):
                tensor.fill_((rank + 1) * k)

        def separate():
            for tensor in inputs:
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.npu.synchronize()

        def packed():
            fused = torch.cat(inputs)
            dist.all_reduce(fused, op=dist.ReduceOp.SUM)
            outputs = fused.split(elements)
            torch.npu.synchronize()
            return outputs

        arm_results = {}
        for label, fn in (("separate", separate), ("packed", packed)):
            samples = []
            for _ in range(args.warmup):
                reset()
                fn()
            for _ in range(args.iterations):
                reset()
                dist.barrier()
                torch.npu.synchronize()
                start = time.perf_counter()
                outputs = fn() if label == "packed" else (fn() or inputs)
                samples.append((time.perf_counter() - start) * 1000)
                if not all(torch.equal(out, exp) for out, exp in zip(outputs, expected)):
                    raise RuntimeError(f"Numerical check failed: {label}, elements={elements}")
            gathered = [None] * world
            dist.all_gather_object(gathered, samples)
            if rank == 0:
                per_iteration = [statistics.median(pair) for pair in zip(*gathered)]
                arm_results[label] = statistics.median(per_iteration)

        if rank == 0:
            results.append({
                "elements_per_tensor": elements,
                "bytes_per_rank_total": elements * 2 * 2,
                "calls_separate": 2,
                "calls_packed": 1,
                "separate_median_ms": arm_results["separate"],
                "packed_median_ms": arm_results["packed"],
                "change_percent": (arm_results["packed"] / arm_results["separate"] - 1) * 100,
                "correct": True,
            })
    if rank == 0:
        for row in results:
            print("RESULT " + json.dumps(row, sort_keys=True), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
