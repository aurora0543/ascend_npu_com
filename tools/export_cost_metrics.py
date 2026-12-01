#!/usr/bin/env python3
"""Export latency and memory costs available in a completed raw experiment run."""
import argparse
import csv
import json
import re
from pathlib import Path


FIELDS = ("experiment", "arm", "rank", "sample", "metric", "value", "unit", "scope", "source")


def emit(rows, experiment, arm, rank, sample, metric, value, unit, scope, source):
    rows.append(dict(experiment=experiment, arm=arm, rank=rank, sample=sample,
                     metric=metric, value=value, unit=unit, scope=scope, source=source))


def export_experiment1(run, rows):
    for path in sorted(run.glob("*.csv")):
        match = re.match(r"(baseline|prefix_cache)_r(\d+)_([a-d])\.csv$", path.name)
        if not match:
            continue
        arm, round_id, position = match.groups()
        with path.open(newline="") as stream:
            for index, record in enumerate(csv.DictReader(stream), 1):
                for metric, unit in (("ttft_ms", "ms"), ("tpot_ms", "ms"),
                                     ("elapsed_ms", "ms"), ("completion_tokens", "tokens")):
                    value = record.get(metric, "")
                    emit(rows, "experiment1", arm, "", f"r{round_id}-{position}-{index}",
                         metric, value, unit, "single streamed HTTP request", path.name)
    # npu-smi reports per-process memory at readiness and after the request set.
    # Keep both snapshots; they are resident-memory observations, not peak memory.
    memory_by_snapshot = {}
    for path in sorted(run.glob("*_npu.txt")):
        match = re.match(r"(baseline|prefix_cache)_r(\d+)_([a-d])_(ready|after)_npu\.txt$", path.name)
        if not match:
            continue
        arm, round_id, position, moment = match.groups()
        for line in path.read_text(errors="replace").splitlines():
            if "mindie_llm_back" not in line:
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 4:
                continue
            try:
                rank = int(cells[0].split()[-1])
                mib = float(cells[-1].split()[0])
            except (ValueError, IndexError):
                continue
            key = (arm, rank, f"r{round_id}-{position}-{moment}", path.name)
            memory_by_snapshot[key] = memory_by_snapshot.get(key, 0) + mib
    for (arm, rank, sample, source), mib in memory_by_snapshot.items():
        emit(rows, "experiment1", arm, rank, sample, "service_process_memory_mb", mib, "MiB",
             "sum of MindIE process resident memory on device at readiness/after request set", source)


def export_experiment2(run, rows):
    log = run / "run.log"
    if not log.is_file():
        raise ValueError(f"Missing {log}")
    for line in log.read_text(errors="replace").splitlines():
        for prefix in ("BATCH_CONTROL ", "BATCH_COST "):
            marker = prefix
            if marker not in line:
                continue
            record = json.loads(line.split(marker, 1)[1])
            arm, sample = record["arm"], record.get("turn", "")
            if prefix == "BATCH_CONTROL ":
                for metric, unit in (("seconds", "s"), ("generated_counts", "tokens")):
                    value = record.get(metric, "")
                    if metric == "generated_counts":
                        value = sum(value) if value else ""
                    emit(rows, "experiment2", arm, 0, sample, metric, value, unit,
                         "two-request PARunner.infer invocation", log.name)
            else:
                emit(rows, "experiment2", arm, record.get("rank", ""), sample,
                     "elapsed_s", record.get("elapsed_s", ""), "s",
                     "two-request arm wall time on rank", log.name)
                emit(rows, "experiment2", arm, record.get("rank", ""), sample,
                     "peak_allocated_bytes", record.get("peak_allocated_bytes", ""), "bytes",
                     "absolute PyTorch NPU allocator peak during arm, including live model memory", log.name)
                emit(rows, "experiment2", arm, record.get("rank", ""), sample,
                     "peak_over_baseline_bytes", record.get("peak_over_baseline_bytes", ""), "bytes",
                     "allocator peak above live model allocation at arm start", log.name)


def export_experiment3(run, rows):
    found = False
    for arm in ("standard", "dap"):
        log = run / arm / "run.log"
        if not log.is_file():
            raise ValueError(f"Missing {log}")
        for line in log.read_text(errors="replace").splitlines():
            if "PREFILL_COST " not in line:
                continue
            found = True
            record = json.loads(line.split("PREFILL_COST ", 1)[1])
            sample = record.get("repetition", "")
            rank = record.get("rank", "")
            emit(rows, "experiment3", arm, rank, sample, "infer_seconds",
                 record.get("seconds", ""), "s", "one paired prefill request inference", log.name)
            emit(rows, "experiment3", arm, rank, sample, "peak_allocated_bytes",
                 record.get("peak_allocated_bytes", ""), "bytes",
                 "absolute PyTorch NPU allocator peak during infer, including live model memory", log.name)
            emit(rows, "experiment3", arm, rank, sample, "peak_over_baseline_bytes",
                 record.get("peak_over_baseline_bytes", ""), "bytes",
                 "allocator peak above live model allocation at infer start", log.name)
    if not found:
        # Older raw runs have inference timing but predate allocator sampling.
        for arm in ("standard", "dap"):
            timing = run / arm / "timing.json"
            if timing.is_file():
                for index, seconds in enumerate(json.loads(timing.read_text()), 1):
                    emit(rows, "experiment3", arm, 0, index, "infer_seconds", seconds, "s",
                         "one paired prefill request inference", timing.name)
            emit(rows, "experiment3", arm, "", "", "peak_allocated_bytes", "", "bytes",
                 "not collected in this run", "")
            emit(rows, "experiment3", arm, "", "", "peak_over_baseline_bytes", "", "bytes",
                 "not collected in this run", "")


def export_experiment5(run, rows):
    for path in sorted(run.glob("round-*/layers-*/rank?.json")):
        record = json.loads(path.read_text())
        arm = f"layers-{record['replicated_layers']}"
        rank, sample = record["rank"], path.parent.parent.name
        for metric, key, unit, scope in (
            ("inference_seconds", "inference_seconds", "s", "model forward; prefill plus decode"),
            ("decode_step_ms", "decode_step_ms", "ms/token", "mean decode forward step"),
            ("peak_decode_allocated_bytes", "peak_decode_allocated_bytes", "bytes", "peak allocated during decode"),
            ("peak_prefill_allocated_bytes", "peak_prefill_allocated_bytes", "bytes", "peak allocated during first forward/prefill"),
            ("prefill_peak_over_baseline_bytes", "prefill_peak_over_baseline_bytes", "bytes", "first forward peak above model allocation before inference"),
            ("decode_peak_over_baseline_bytes", "decode_peak_over_baseline_bytes", "bytes", "decode peak above model/KV allocation at decode start"),
            ("first_token_step_ms", "first_token_step_ms", "ms", "first forward step; prefill plus first token proxy"),
            ("replicated_weight_mib", "replicated_weight_mib", "MiB", "additional locally replicated MLP weights per rank"),
        ):
            emit(rows, "experiment5", arm, rank, sample, metric, record.get(key, ""), unit, scope, path.name)
    for path in sorted(run.glob("round-*/quality.json")):
        for record in json.loads(path.read_text()):
            arm=f"layers-{record['layers']}"
            sample=path.parent.name
            for metric,key,unit in (
                ("first_differing_output_token","first_differing_output_token","token index, 1-based"),
                ("output_token_agreement_pct","output_token_agreement_pct","%"),
                ("compared_common_prefix_logits_positions","compared_common_prefix_logits_positions","positions"),
                ("common_prefix_topk_overlap_mean","common_prefix_topk_overlap_mean","candidates/position"),
                ("common_prefix_candidate_logit_abs_error_max","common_prefix_candidate_logit_abs_error_max","logit"),
                ("common_prefix_candidate_logit_abs_error_mean","common_prefix_candidate_logit_abs_error_mean","logit"),
                ("first_divergence_baseline_top1_margin","first_divergence_baseline_top1_margin","logit"),
                ("first_divergence_variant_top1_margin","first_divergence_variant_top1_margin","logit"),
                ("first_divergence_topk_candidate_overlap","first_divergence_topk_candidate_overlap","candidates"),
            ):
                emit(rows,"experiment5",arm,"0",sample,metric,record.get(key,""),unit,
                     "same-prefix top-8 logit precision diagnostic",path.name)


def export_experiment4(run, rows):
    for arm in ("mode-0", "mode-1"):
        path = run / f"{arm}.log"
        for line in path.read_text(errors="replace").splitlines():
            match = re.search(r"\bseconds=([0-9.]+)", line) if line.startswith("PROFILE_RESULT") else None
            if match:
                emit(rows, "experiment4", arm, "", 1, "seconds", match.group(1), "s",
                     "PARunner.infer", path.name)


def export_flashcomm(run, rows):
    for arm in ("off", "on"):
        path = run / arm / "run.log"
        for line in path.read_text(errors="replace").splitlines():
            match = re.search(r"\bseconds=([0-9.]+)", line) if line.startswith("RESULT_FLASHCOMM") else None
            if match:
                emit(rows, "flashcomm", arm, "", 1, "seconds", match.group(1), "s",
                     "PARunner.infer", path.name)


EXPORTERS = {"experiment1": export_experiment1, "experiment2": export_experiment2,
             "experiment3": export_experiment3, "experiment4": export_experiment4,
             "experiment5": export_experiment5, "flashcomm": export_flashcomm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPORTERS)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    EXPORTERS[args.experiment](args.run, rows)
    output = args.output or args.run / "analysis" / "cost_metrics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison = args.run / "analysis" / f"{args.experiment}-comparison.csv"
    if comparison.is_file():
        with comparison.open(newline="") as stream:
            for record in csv.DictReader(stream):
                scope = record.get("communication_window", "")
                for metric in ("calls", "event_ms", "logical_bytes", "workload_ms"):
                    for suffix, arm in (("before", record.get("baseline", "baseline")),
                                        ("after", record.get("variant", "variant"))):
                        value = record.get(f"{metric}_{suffix}", "")
                        emit(rows, args.experiment, arm, record.get("device_or_rank", ""),
                             "comparison", metric, value, {"calls": "calls", "event_ms": "ms",
                             "logical_bytes": "bytes", "workload_ms": "ms"}[metric], scope,
                             comparison.name)
    if not rows:
        raise SystemExit(f"No cost metrics extracted from {args.run}")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
