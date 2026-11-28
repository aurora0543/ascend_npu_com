#!/usr/bin/env python3
"""Synthetic TP=2 HCCL pipeline test for exposed wait reduction (not a Qwen graph)."""

import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--elements-per-chunk", type=int, default=131072)
    parser.add_argument("--matrix-dim", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl")
    world = dist.get_world_size()
    if world != 2:
        raise RuntimeError(f"Expected 2 ranks, got {world}")

    n = args.elements_per_chunk
    chunks = [torch.full((n,), rank + 1, dtype=torch.float16, device="npu")
              for _ in range(args.chunks)]
    dim = args.matrix_dim
    matrix = torch.full((dim, dim), 1.0 / dim, dtype=torch.float16, device="npu")
    # A deterministic local calculation that is independent across chunks.
    compute_in = torch.ones((dim, dim), dtype=torch.float16, device="npu")
    computed = [torch.empty_like(compute_in) for _ in chunks]
    comm_stream = torch.npu.Stream()

    def reset():
        for t in chunks:
            t.fill_(rank + 1)

    def compute(i):
        computed[i].copy_(torch.matmul(compute_in, matrix))

    def serial():
        for i in range(len(chunks)):
            dist.all_reduce(chunks[i], op=dist.ReduceOp.SUM)
            compute(i)
        torch.npu.synchronize()

    def pipelined():
        works = []
        for i, tensor in enumerate(chunks):
            with torch.npu.stream(comm_stream):
                works.append(dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=True))
            if i:
                # Work.wait inserts the dependency before compute consumes the prior chunk.
                works[i - 1].wait()
                compute(i - 1)
        works[-1].wait()
        compute(len(chunks) - 1)
        torch.npu.synchronize()

    rows = []
    for label, fn in (("serial", serial), ("pipelined", pipelined)):
        samples = []
        for iteration in range(args.warmup + args.iterations):
            reset()
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            fn()
            elapsed = (time.perf_counter() - start) * 1000
            if iteration >= args.warmup:
                samples.append(elapsed)
            if not all(torch.all(t == 3).item() for t in chunks):
                raise RuntimeError(f"HCCL correctness failed in {label}")
            if not all(torch.allclose(x, torch.ones_like(x), atol=1e-3, rtol=1e-3)
                       for x in computed):
                raise RuntimeError(f"compute correctness failed in {label}")
        gathered = [None] * world
        dist.all_gather_object(gathered, samples)
        if rank == 0:
            per_iteration = [statistics.median(pair) for pair in zip(*gathered)]
            rows.append({
                "variant": label,
                "chunks": args.chunks,
                "elements_per_chunk": n,
                "bytes_per_rank": args.chunks * n * 2,
                "collective_calls": args.chunks,
                "median_ms": statistics.median(per_iteration),
                "p95_ms": sorted(per_iteration)[max(0, int(len(per_iteration) * .95) - 1)],
                "correct": True,
            })
    if rank == 0:
        serial_ms = rows[0]["median_ms"]
        for row in rows:
            row["change_vs_serial_percent"] = (row["median_ms"] / serial_ms - 1) * 100
            print("RESULT " + json.dumps(row, sort_keys=True), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
