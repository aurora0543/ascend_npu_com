#!/usr/bin/env python3
"""Two-rank HCCL microbenchmark: same payload, one vs sequential chunked AllReduce."""

import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=4 * 1024 * 1024,
                        help="total FP16 elements per rank (default: 8 MiB)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--chunk-elements", default="262144,524288,1048576,2097152",
                        help="comma-separated FP16 element counts per chunk")
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise RuntimeError(f"Expected 2 ranks, got {world}")

    values = [args.elements] + [int(v) for v in args.chunk_elements.split(",") if v]
    if any(v <= 0 or args.elements % v for v in values[1:]):
        raise ValueError("each chunk size must be positive and divide --elements exactly")

    results = []
    for chunk in values:
        chunks = [torch.full((chunk,), rank + 1, dtype=torch.float16, device="npu")
                  for _ in range(args.elements // chunk)]
        # Equal-sized chunks make the unchunked case a single collective.
        def run_once():
            for tensor in chunks:
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.npu.synchronize()

        for _ in range(args.warmup):
            # Restore rank-local input before every reduction.
            for tensor in chunks:
                tensor.fill_(rank + 1)
            run_once()
        samples = []
        for _ in range(args.iterations):
            for tensor in chunks:
                tensor.fill_(rank + 1)
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            run_once()
            samples.append((time.perf_counter() - start) * 1000)

        valid = all(bool(torch.all(t == 3).item()) for t in chunks)
        if not valid:
            raise RuntimeError(f"AllReduce output validation failed for chunk={chunk}")
        gathered = [None] * world
        dist.all_gather_object(gathered, samples)
        if rank == 0:
            per_iteration = [statistics.median(pair) for pair in zip(*gathered)]
            results.append({
                "elements": args.elements,
                "bytes_per_rank": args.elements * 2,
                "chunk_elements": chunk,
                "collective_calls": args.elements // chunk,
                "iterations": args.iterations,
                "median_ms": statistics.median(per_iteration),
                "p95_ms": sorted(per_iteration)[max(0, int(len(per_iteration) * 0.95) - 1)],
                "correct": valid,
            })

    if rank == 0:
        for row in results:
            print("RESULT " + json.dumps(row, sort_keys=True), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
