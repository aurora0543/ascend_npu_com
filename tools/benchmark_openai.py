#!/usr/bin/env python3
"""Measure streamed OpenAI-compatible chat completions and save per-request timings."""
import argparse
import csv
import json
import os
import ssl
import statistics
import time
import urllib.error
import urllib.request


def request_once(url, model, prompt, max_tokens, api_key, insecure):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    context = ssl._create_unverified_context() if insecure else None
    start = time.perf_counter()
    first = None
    times = []
    content = []
    output_tokens = None
    finished = False
    with urllib.request.urlopen(req, context=context, timeout=600) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError("Invalid JSON in completion stream") from exc
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage")
            if usage and usage.get("completion_tokens") is not None:
                output_tokens = usage["completion_tokens"]
            choices = chunk.get("choices") or []
            if choices and choices[0].get("finish_reason") is not None:
                finished = True
            if choices and (choices[0].get("delta", {}).get("content") or
                            choices[0].get("delta", {}).get("reasoning_content")):
                now = time.perf_counter()
                if first is None:
                    first = now
                times.append(now)
                content.append(choices[0]["delta"].get("content") or "")
        else:
            if not finished:
                raise RuntimeError("Completion stream closed before a terminal event")
    if not times:
        raise RuntimeError("Completion stream contained no generated content")
    end = time.perf_counter()
    ttft = first - start if first else None
    gaps = [(b - a) * 1000 for a, b in zip(times, times[1:])]
    tpot = statistics.mean(gaps) if gaps else None
    return {
        "ttft_ms": round(ttft * 1000, 3) if ttft is not None else "",
        "tpot_ms": round(tpot, 3) if tpot is not None else "",
        "elapsed_ms": round((end - start) * 1000, 3),
        "stream_chunks": len(times),
        "output_text": "".join(content),
        "completion_tokens": output_tokens if output_tokens is not None else "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="https://127.0.0.1:1025/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Write a short sentence about parallel computing.")
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--label", default="baseline", help="CSV treatment label")
    parser.add_argument("--output", default="benchmark.csv")
    parser.add_argument("--api-key", default=os.getenv("MINDIE_API_KEY", ""))
    parser.add_argument("--insecure", action="store_true", help="Skip TLS verification for local test endpoints")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    rows = []
    for index in range(args.repeat):
        print(f"[{index + 1}/{args.repeat}] {args.label}", flush=True)
        result = request_once(args.url, args.model, args.prompt, args.max_tokens, args.api_key, args.insecure)
        rows.append({"label": args.label, "request": index + 1, "prompt_chars": len(args.prompt), **result})
        print(json.dumps(rows[-1]), flush=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
