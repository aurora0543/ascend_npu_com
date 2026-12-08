"""Export request TTFT, TPOT and SLO attainment from AIS-Bench raw data (ms)."""
import csv
import json
import math
import os
import sys
from pathlib import Path


def summarize(root):
    root = Path(root)
    files = list((root / "ais_bench").rglob("*_details.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one AIS-Bench request detail file in {root}")
    data = json.loads(files[0].read_text())["requests"]
    expected = int(os.environ.get("AIS_BENCH_CONCURRENCY", "50"))
    if len(data["id"]) != expected or len(set(data["id"])) != expected:
        raise ValueError(f"Expected all {expected} distinct submitted requests in AIS-Bench details")
    rows = []
    for i, request_id in enumerate(data["id"]):
        ttft = data["prefill_latency"][i]
        count = data["generate_tokens_len"][i]
        success = data["is_success"][i] and not data["is_empty"][i]
        tpot = (data["seq_latency"][i] - ttft) / (count - 1) if count > 1 else None
        valid = success and count > 1 and math.isfinite(ttft) and ttft > 0 and tpot is not None and math.isfinite(tpot) and tpot >= 0
        rows.append(dict(id=request_id, success=bool(success), output_tokens=count,
                         ttft_ms=ttft, tpot_ms=tpot,
                         ttft_pass=bool(valid and ttft <= 2000),
                         tpot_pass=bool(valid and tpot <= 100),
                         both_pass=bool(valid and ttft <= 2000 and tpot <= 100)))
    with (root / "request_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    def percentile(values, p):
        values = sorted(values)
        at = (len(values) - 1) * p
        lo = int(at)
        hi = min(lo + 1, len(values) - 1)
        return values[lo] + (values[hi] - values[lo]) * (at - lo)
    result = dict(requests=len(rows), success=sum(r["success"] for r in rows),
                  output_tokens_min=min(r["output_tokens"] for r in rows),
                  output_tokens_max=max(r["output_tokens"] for r in rows),
                  ttft_limit_ms=2000, tpot_limit_ms=100,
                  denominator="all submitted requests, including failed/invalid requests")
    for key in ("ttft_ms", "tpot_ms"):
        values = [r[key] for r in rows if r["success"] and r[key] is not None and math.isfinite(r[key]) and r[key] >= 0]
        result[key] = {"mean": sum(values)/len(values), "p50": percentile(values, .5),
                       "p95": percentile(values, .95)} if values else None
    for key in ("ttft_pass", "tpot_pass", "both_pass"):
        result[key + "_rate"] = sum(r[key] for r in rows) / len(rows)
    (root / "slo_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(root.name, json.dumps(result))
    return result


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        summarize(arg)
