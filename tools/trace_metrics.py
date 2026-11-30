"""Summarize one experiment arm's request-scoped torch_npu traces by rank."""
import argparse
import csv
import json
from pathlib import Path
from math import isfinite

WIDTH = {"FP16": 2, "FLOAT16": 2, "BF16": 2, "BFLOAT16": 2, "FP32": 4,
         "FLOAT32": 4, "INT32": 4, "INT64": 8, "INT8": 1, "UINT8": 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for rank in (0, 1):
        paths = sorted((args.root / f"rank{rank}").rglob("trace_view.json"))
        if len(paths) != args.expected:
            parser.error(f"rank {rank}: expected {args.expected} traces, found {len(paths)}")
        for index, path in enumerate(paths, 1):
            trace = json.loads(path.read_text())
            events = trace["traceEvents"] if isinstance(trace, dict) else trace
            calls = payload = duration = 0
            for event in events:
                if not event.get("name", "").startswith("hcom_") or "dur" not in event:
                    continue
                try:
                    fields = event["args"]
                    count = int(fields["count"])
                    width = WIDTH[str(fields["data_type"]).upper()]
                    micros = float(event["dur"])
                    if count < 0 or not isfinite(micros) or micros < 0:
                        raise ValueError("invalid count or duration")
                except (KeyError, TypeError, ValueError) as exc:
                    parser.error(f"{path}: invalid HCCL event {event['name']}: {exc}")
                payload += count * width
                calls += 1
                duration += micros
            if calls == 0:
                parser.error(f"No HCCL events in {path}")
            rows.append((rank, index, calls, payload, duration / 1000, path.relative_to(args.root)))
    output = args.output or args.root / "trace_metrics.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rank", "infer_index", "calls", "logical_bytes", "event_ms", "trace"))
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
