#!/usr/bin/env python3
"""Send requests with a long identical prefix and distinct suffixes."""
import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_openai import request_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:1025/v1/chat/completions")
    parser.add_argument("--model", default="qwen25_7b")
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--prefix-words", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--warmup", action="store_true", help="send one unrelated warm-up request first")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.requests < 2 or args.prefix_words < 128:
        parser.error("use at least 2 requests and 128 prefix words")

    prefix = " ".join(["shared"] * args.prefix_words)
    if args.warmup:
        warmup_prompt = "This is an unrelated warmup request. Reply with one short word."
        result = request_once(args.url, args.model, warmup_prompt, 4, "", False)
        print({"label": args.label, "warmup": True, **result}, flush=True)
    rows = []
    for i in range(args.requests):
        prompt = f"{prefix}\nQuestion {i + 1}: Give one short observation about this shared context."
        result = request_once(args.url, args.model, prompt, args.max_tokens, "", False)
        row = {"label": args.label, "request": i + 1, "prefix_words": args.prefix_words, **result}
        rows.append(row)
        print(row, flush=True)

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    ttfts = [float(row["ttft_ms"]) for row in rows if row["ttft_ms"] != ""]
    if ttfts:
        print(f"{args.label} TTFT median: {statistics.median(ttfts):.3f} ms")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
