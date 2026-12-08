#!/usr/bin/env python3
"""Compare greedy output from two OpenAI-compatible MindIE endpoints."""
import argparse
import json
import urllib.request
from pathlib import Path


def complete(url, model, prompt, max_tokens):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1,
        "seed": 1234,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"]


def capture(url, model, prompts_path, max_tokens, output_path):
    prompts = [json.loads(line)["question"] for line in Path(prompts_path).read_text().splitlines() if line.strip()]
    rows = []
    for index, prompt in enumerate(prompts, 1):
        text = complete(url, model, prompt, max_tokens)
        rows.append({"index": index, "text": text})
        print(f"captured {index}/{len(prompts)}", flush=True)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return rows


def compare_captures(baseline_path, candidate_path, tokenizer_path, output_path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False)
    baseline = [json.loads(line)["text"] for line in Path(baseline_path).read_text().splitlines() if line.strip()]
    candidate = [json.loads(line)["text"] for line in Path(candidate_path).read_text().splitlines() if line.strip()]
    if len(baseline) != len(candidate):
        raise ValueError(f"Capture size mismatch: {len(baseline)} vs {len(candidate)}")
    rows = []
    for index, (left, right) in enumerate(zip(baseline, candidate), 1):
        left_ids = tokenizer.encode(left, add_special_tokens=False)
        right_ids = tokenizer.encode(right, add_special_tokens=False)
        rows.append({"index": index, "baseline_text": left, "candidate_text": right,
                     "baseline_tokens": len(left_ids), "candidate_tokens": len(right_ids),
                     "exact_match": left_ids == right_ids,
                     "token_edit_similarity": edit_similarity(left_ids, right_ids)})
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    summary = {"requests": len(rows), "exact_match_rate": sum(r["exact_match"] for r in rows) / max(len(rows), 1),
               "mean_token_edit_similarity": sum(r["token_edit_similarity"] for r in rows) / max(len(rows), 1),
               "interpretation": "output agreement only; not labeled task accuracy"}
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def edit_similarity(left, right):
    if not left and not right:
        return 1.0
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        next_row = [i]
        for j, b in enumerate(right, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = next_row
    return 1.0 - row[-1] / max(len(left), len(right))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, help="JSONL containing a question field")
    parser.add_argument("--tokenizer", required=True, help="FP16 model tokenizer directory")
    parser.add_argument("--baseline-url", required=True, help="OpenAI chat completions endpoint")
    parser.add_argument("--candidate-url", required=True, help="OpenAI chat completions endpoint")
    parser.add_argument("--model", required=True, help="MindIE model name")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--capture-only", action="store_true", help="Capture responses from --baseline-url only")
    parser.add_argument("--baseline-capture")
    parser.add_argument("--candidate-capture")
    args = parser.parse_args()

    if args.capture_only:
        if not args.baseline_url:
            parser.error("--baseline-url is required with --capture-only")
        capture(args.baseline_url, args.model, args.prompts, args.max_tokens, args.output)
        return
    if args.baseline_capture and args.candidate_capture:
        compare_captures(args.baseline_capture, args.candidate_capture, args.tokenizer, args.output)
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    prompts = [json.loads(line)["question"] for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    rows = []
    for index, prompt in enumerate(prompts, 1):
        baseline = complete(args.baseline_url, args.model, prompt, args.max_tokens)
        candidate = complete(args.candidate_url, args.model, prompt, args.max_tokens)
        base_ids = tokenizer.encode(baseline, add_special_tokens=False)
        candidate_ids = tokenizer.encode(candidate, add_special_tokens=False)
        row = {
            "index": index,
            "baseline_text": baseline,
            "candidate_text": candidate,
            "baseline_tokens": len(base_ids),
            "candidate_tokens": len(candidate_ids),
            "exact_match": base_ids == candidate_ids,
            "token_edit_similarity": edit_similarity(base_ids, candidate_ids),
        }
        rows.append(row)
        print(f"{index}/{len(prompts)} exact={row['exact_match']} similarity={row['token_edit_similarity']:.4f}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    exact = sum(row["exact_match"] for row in rows) / len(rows) if rows else 0.0
    similarity = sum(row["token_edit_similarity"] for row in rows) / len(rows) if rows else 0.0
    summary = {"requests": len(rows), "exact_match_rate": exact, "mean_token_edit_similarity": similarity,
               "interpretation": "output agreement only; not labeled task accuracy"}
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
