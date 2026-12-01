#!/usr/bin/env python3
"""Fail a fresh suite run if a required per-experiment cost was not captured."""
import argparse
import csv
from pathlib import Path


REQUIRED = {
    "experiment1": ("ttft_ms", "tpot_ms", "elapsed_ms", "service_process_memory_mb",
                    "calls", "event_ms", "logical_bytes"),
    "experiment2": ("seconds", "elapsed_s", "peak_allocated_bytes", "peak_over_baseline_bytes",
                    "calls", "event_ms", "logical_bytes"),
    "experiment3": ("infer_seconds", "peak_allocated_bytes", "peak_over_baseline_bytes",
                    "calls", "event_ms", "logical_bytes"),
    "experiment5": ("inference_seconds", "decode_step_ms", "peak_decode_allocated_bytes",
                    "peak_prefill_allocated_bytes", "prefill_peak_over_baseline_bytes",
                    "decode_peak_over_baseline_bytes", "first_token_step_ms", "replicated_weight_mib",
                    "compared_common_prefix_logits_positions", "common_prefix_candidate_logit_abs_error_max",
                    "common_prefix_candidate_logit_abs_error_mean", "output_token_agreement_pct",
                    "calls", "event_ms", "logical_bytes"),
    "experiment4": ("seconds", "calls", "event_ms", "logical_bytes"),
    "flashcomm": ("seconds", "calls", "event_ms", "logical_bytes"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=REQUIRED)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    with args.metrics.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    missing = [metric for metric in REQUIRED[args.experiment]
               if not any(row["metric"] == metric and row["value"] != "" for row in rows)]
    if missing:
        raise SystemExit(f"{args.experiment}: missing cost metrics in {args.metrics}: {', '.join(missing)}")
    print(f"{args.experiment}: cost metrics complete ({args.metrics})")


if __name__ == "__main__":
    main()
