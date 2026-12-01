"""Build per-experiment comparisons and combine completed comparison tables."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import re
from statistics import median


BASELINES = {
    "experiment1": "baseline", "experiment2": "separate", "experiment3": "standard",
    "experiment4": "mode-0", "experiment5": "layers-0", "flashcomm": "off",
}
METRICS = ("calls", "event_ms", "logical_bytes", "workload_ms")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def workload(experiment, run):
    """Return timings with their original measured boundary and quality evidence."""
    timings = defaultdict(list)
    quality = "launcher_output_check_passed"
    if experiment == "experiment1":
        outputs = defaultdict(list)
        for path in sorted(run.glob("*_r*_[a-d].csv")):
            arm = path.stem.rsplit("_", 2)[0]
            rows = read_rows(path)
            timings[arm].append(sum(float(row["elapsed_ms"]) for row in rows))
            if rows and "output_text" in rows[0]:
                outputs[arm].append(tuple(row["output_text"] for row in rows))
        quality = "unavailable"
        if outputs["baseline"] and outputs["prefix_cache"]:
            quality = ("all_request_text_equal" if len(set(outputs["baseline"] + outputs["prefix_cache"])) == 1
                       else "request_text_differs")
        return timings, "sum_of_measured_http_requests", quality
    if experiment == "experiment2":
        for line in (run / "run.log").read_text().splitlines():
            if line.startswith("BATCH_CONTROL "):
                row = json.loads(line.split(" ", 1)[1])
                timings[row["arm"]].append(1000 * row["seconds"])
        return timings, "paired_PARunner_infer", quality
    if experiment == "experiment3":
        for arm in ("standard", "dap"):
            path = run / arm / "timing.json"
            if path.exists():
                timings[arm].extend(1000 * value for value in json.loads(path.read_text()))
    elif experiment == "experiment5":
        for path in sorted(run.glob("round-*/layers-*/rank*.json")):
            row = json.loads(path.read_text())
            timings[path.parent.name, row["rank"]].append(1000 * row["inference_seconds"])
        quality = "token_ids_equal"
        for path in sorted(run.glob("round-*/quality.json")):
            if any(not row.get("baseline_tokens_equal", False) for row in json.loads(path.read_text())):
                quality = "token_ids_diverge_with_shared_prefix_precision_metrics"
                break
        return timings, "sum_of_prefill_and_decode_step_wall_time", quality
    else:
        quality = "token_ids_equal" if experiment == "experiment4" else "output_text_and_counts_equal"
        for arm in (("mode-0", "mode-1") if experiment == "experiment4" else ("off", "on")):
            path = run / (f"{arm}.log" if experiment == "experiment4" else f"{arm}/run.log")
            marker = "PROFILE_RESULT" if experiment == "experiment4" else "RESULT_FLASHCOMM"
            if not path.is_file():
                quality = "unavailable"
                continue
            for line in path.read_text().splitlines():
                match = re.search(r"\bseconds=([0-9.]+)", line) if line.startswith(marker) else None
                if match:
                    timings[arm].append(1000 * float(match[1]))
    return timings, "PARunner_infer", quality


def comparisons(experiment, run, metrics):
    timings, timing_scope, quality = workload(experiment, run)
    if (run / "QUALITY_FAILED").exists():
        quality = "output_check_failed"
    groups = defaultdict(dict)
    for row in metrics:
        groups[row["device_or_rank"], row["window"]][row["arm"]] = row
    for (rank, window), arms in groups.items():
        baseline = BASELINES[experiment]
        for arm in arms:
            if arm == baseline:
                continue
            record = dict(experiment=experiment, run=str(run), baseline=baseline, variant=arm,
                          device_or_rank=rank, communication_window=window,
                          run_parameters=str(run / "run_metadata.txt"),
                          profiler="msprof" if experiment == "experiment1" else "torch_npu",
                          workload_window=timing_scope, output_check=quality,
                          compute_device_ms_status="not_collected",
                          physical_link_bytes_status="not_collected")
            for metric in METRICS:
                values = []
                for name in (baseline, arm):
                    if metric == "workload_ms":
                        samples = timings.get((name, int(rank))) or timings.get(name, [])
                        values.append(median(samples) if samples else None)
                    else:
                        value = arms[name][metric]
                        values.append(float(value) if value else None)
                before, after = values
                record[f"{metric}_before"] = before
                record[f"{metric}_after"] = after
                record[f"{metric}_reduction_pct"] = (
                    100 * (before - after) / before if before and after is not None else None)
            yield record


def write_comparisons(path, rows):
    if not rows:
        raise ValueError(f"No paired metrics for {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(suite, experiments=None):
    rows = []
    for experiment in experiments or BASELINES:
        path = suite / experiment / f"{experiment}-comparison.csv"
        table = read_rows(path)
        if not table or any(row["experiment"] != experiment for row in table):
            raise ValueError(f"Missing or incorrect experiment in {path}")
        if rows and list(table[0]) != list(rows[0]):
            raise ValueError(f"Incompatible comparison columns in {path}")
        rows.extend(table)
    write_comparisons(suite / "comparison.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--only", help="comma-separated experiment IDs to include")
    args = parser.parse_args()
    selected = None
    if args.only:
        selected = [item.strip() for item in args.only.split(",") if item.strip()]
        unknown = set(selected) - BASELINES.keys()
        if unknown:
            parser.error(f"unsupported experiment(s): {','.join(sorted(unknown))}")
        if not selected or len(selected) != len(set(selected)):
            parser.error("--only must contain unique experiment IDs")
    main(args.suite, selected)
