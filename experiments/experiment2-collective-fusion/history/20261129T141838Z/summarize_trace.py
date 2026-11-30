#!/usr/bin/env python3
"""Export per-rank HCCL calls and API payload from this run's torch profiler traces."""
import csv
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "profiler"
OUT = Path(__file__).resolve().parent / "trace_metrics.csv"
DTYPE_BYTES = {"FP16": 2, "FLOAT16": 2, "BF16": 2, "BFLOAT16": 2,
               "FP32": 4, "FLOAT32": 4, "INT8": 1, "UINT8": 1,
               "INT32": 4, "INT64": 8}
# Each rank executes separate, separate, batch, batch, separate, separate per round.
ARM_BY_CALL = ["separate", "separate", "batch", "batch", "separate", "separate"] * 3

by_pid = defaultdict(list)
for path in glob.glob(str(ROOT / "*" / "ASCEND_PROFILER_OUTPUT" / "trace_view.json")):
    trace_dir = Path(path).parents[1]
    parts = trace_dir.name.split("_")
    pid, timestamp = parts[1], parts[2]
    by_pid[pid].append((timestamp, trace_dir.name, Path(path)))

rows = []
for pid, traces in sorted(by_pid.items()):
    traces.sort()
    if len(traces) != len(ARM_BY_CALL):
        raise SystemExit(f"rank process {pid}: expected {len(ARM_BY_CALL)} traces, found {len(traces)}")
    for idx, (_, trace_name, path) in enumerate(traces):
        events = json.loads(path.read_text())
        calls, payload, duration_us = Counter(), 0, 0.0
        for event in events:
            name = event.get("name", "").split("__", 1)[0]
            if not name.startswith("hcom_"):
                continue
            args = event.get("args", {})
            calls[name.removeprefix("hcom_")] += 1
            duration_us += float(event.get("dur", 0))
            dtype = str(args.get("data_type", "FP16")).upper()
            if dtype not in DTYPE_BYTES:
                raise SystemExit(f"unknown trace data type {dtype} in {trace_name}")
            payload += int(args.get("count", 0)) * DTYPE_BYTES[dtype]
        rows.append({"pid": pid, "trace": trace_name, "round": idx // 6 + 1,
                     "call_index": idx % 6 + 1, "arm": ARM_BY_CALL[idx],
                     "all_reduce": calls["allReduce"], "all_gather": calls["allGather"],
                     "all_gatherv": calls["allGatherv"], "reduce_scatterv": calls["reduceScatterv"],
                     "collective_calls": sum(calls.values()), "payload_bytes": payload,
                     "event_duration_ms": round(duration_us / 1000, 6)})

with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} rank-level traces to {OUT}")
