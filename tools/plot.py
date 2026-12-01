"""Extract a completed A/B run, print communication metrics, and draw plots."""
import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

from compare_suite import comparisons, write_comparisons
from export_experiment1 import arm_profiles, verify

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "experiment1": "experiment1-prefix-cache",
    "experiment2": "experiment2-collective-fusion",
    "experiment3": "experiment3-dap-dual-microbatch",
    "experiment4": "experiment4-chunked-collective",
    "experiment5": "experiment5-local-mlp-recomputation",
    "flashcomm": "flashcomm",
}


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def hccl(folder, device, tmp):
    table = tmp / "hccl.csv"
    subprocess.run([sys.executable, ROOT / "tools/summarize_hccl.py", folder,
                    "--device", f"device_{device}", "--output", table], check=True)
    rows = [r for r in read_csv(table) if r["collective"].startswith("hcom_")]
    if not rows or len({r["profile_db"] for r in rows}) != 1:
        raise ValueError(f"Expected one device report with collective events: {folder}, device {device}")
    logical_bytes = sum(int(r["logical_bytes"]) for r in rows if r["logical_bytes"] != "")
    if any(r["logical_bytes"] == "" for r in rows):
        logical_bytes = None
    return (sum(int(r["count"]) for r in rows),
            sum(float(r["total_time_ns"]) for r in rows) / 1e6,
            logical_bytes)


REQUEST_ARMS = {
    "experiment3": (("standard", "dap"), 5),
    "experiment4": (("mode-0", "mode-1"), 1),
    "flashcomm": (("off", "on"), 1),
}


def extract_request_traces(run, exp, tmp, samples):
    arms, count = REQUEST_ARMS[exp]
    for arm in arms:
        table = tmp / f"{arm}.csv"
        subprocess.run([sys.executable, ROOT / "tools/trace_metrics.py", run / arm,
                        "--expected", str(count), "--output", table], check=True)
        rows = read_csv(table)
        for rank in (0, 1):
            values = [tuple(float(row[key]) for key in ("calls", "event_ms", "logical_bytes"))
                      for row in rows if int(row["rank"]) == rank]
            window = "post-warmup request"
            if samples is not None:
                samples.extend((arm, rank, window, *value, index)
                               for index, value in enumerate(values))
            yield arm, rank, window, *map(median, zip(*values))


def extract(run, exp, tmp, sample_rows=None):
    if exp in REQUEST_ARMS:
        yield from extract_request_traces(run, exp, tmp, sample_rows)
    elif exp == "experiment1":
        measurements = defaultdict(list)
        for arm_dir, profile in arm_profiles(run):
            arm, round_id, position = re.fullmatch(
                r"(baseline|prefix_cache)_r(\d+)_([a-d])_msprof", arm_dir.name).groups()
            verify(profile)
            calls, ms, logical_bytes = hccl(profile, 1, tmp)
            pair = (int(round_id)-1)*2 + (0 if position in ("a", "b") else 1)
            row=(arm, 1, "service window", calls, ms, logical_bytes, pair)
            measurements[arm].append(row)
            if sample_rows is not None:
                sample_rows.append(row)
        for arm, values in measurements.items():
            yield arm, 1, "service window", *(None if i == 5 and any(row[i] is None for row in values)
                                              else median(row[i] for row in values)
                                              for i in (3,4,5))
    elif exp == "experiment2":
        logs = [json.loads(line.split("BATCH_CONTROL ", 1)[1]) for line in
                (run / "run.log").read_text().splitlines() if "BATCH_CONTROL {" in line]
        order = [r["arm"] for r in logs]
        rounds, remainder = divmod(len(order), 4)
        if not rounds or remainder or order != ["separate", "batch", "batch", "separate"] * rounds:
            raise ValueError("Incomplete ABBA request log")
        table = tmp / "traces.csv"
        subprocess.run([sys.executable, ROOT / "tools/trace_metrics.py", run / "profiler",
                        "--expected", str(6 * rounds), "--output", table], check=True)
        traces = read_csv(table)
        for rank in (0, 1):
            events = iter(r for r in traces if int(r["rank"]) == rank)
            per_arm = defaultdict(list)
            for turn, arm in enumerate(order):
                pair = [next(events) for _ in range(2 if arm == "separate" else 1)]
                values = [sum(float(r[k]) for r in pair)
                          for k in ("calls", "event_ms", "logical_bytes")]
                if sample_rows is not None:
                    pair_index = (turn // 4) * 2 + (0 if turn % 4 < 2 else 1)
                    sample_rows.append((arm, rank, "two requests (median)", *values, pair_index))
                per_arm[arm].append(values)
            for arm, values in per_arm.items():
                yield arm, rank, "two requests (median)", *map(median, zip(*values))
    else:
        rounds=sorted(p for p in run.glob("round-*") if p.is_dir() and re.fullmatch(r"round-\d+", p.name))
        if not rounds:
            raise ValueError(f"No complete measured rounds under {run}")
        measurements=defaultdict(list)
        for round_path in rounds:
            round_id=int(round_path.name.split("-")[1])
            for layers in (0, 2, 4, 8, 16):
                arm=f"layers-{layers}"; folder=round_path/arm
                table=tmp/f"traces-{round_id}-{layers}.csv"
                subprocess.run([sys.executable, ROOT / "tools/trace_metrics.py", folder / "profiler",
                                "--expected", "1", "--output", table], check=True)
                traces={int(row["rank"]):row for row in read_csv(table)}
                for rank in (0,1):
                    record=json.loads((folder/f"rank{rank}.json").read_text())
                    steps=record["decode_steps"]
                    if steps <= 0 or record["rank"] != rank or record["replicated_layers"] != layers:
                        raise ValueError(f"Invalid decode record: {folder}, rank {rank}")
                    pair=(round_id-1)
                    sample=(arm,rank,"decode token",record["allreduce_calls"]/steps,
                            None,record["logical_input_bytes"]/steps,pair)
                    measurements[arm,rank,"decode token"].append(sample)
                    if sample_rows is not None: sample_rows.append(sample)
                    trace=traces[rank]
                    window=f"decode profile ({record['profile_steps']} steps)"
                    expected=record['profile_steps']*(56-layers)
                    if float(trace['calls']) != expected:
                        raise ValueError(f"Incomplete decode trace for {folder}, rank {rank}: {trace['calls']} != {expected}")
                    sample=(arm,rank,window,float(trace["calls"]),
                            float(trace["event_ms"]),float(trace["logical_bytes"]),pair)
                    measurements[arm,rank,window].append(sample)
                    if sample_rows is not None: sample_rows.append(sample)
        for (arm,rank,window),values in measurements.items():
            yield arm,rank,window,*(None if all(v[i] is None for v in values)
                                    else median(v[i] for v in values if v[i] is not None)
                                    for i in (3,4,5))


FIELDS = ("arm", "device_or_rank", "window", "calls", "event_ms", "logical_bytes")


TITLES = {
    "experiment1": "Prefix caching",
    "experiment2": "Native request batching",
    "experiment3": "DAP prefill",
    "experiment4": "Chunked attention reduction",
    "experiment5": "Local MLP recomputation",
    "flashcomm": "FlashComm long prefill",
}
ARM_LABELS = {"standard": "Standard batch", "dap": "DAP dual microbatch",
              "mode-0": "Chunking off", "mode-1": "Chunking on",
              "off": "FlashComm off", "on": "FlashComm on",
              "baseline": "Baseline", "prefix_cache": "Prefix cache",
              "separate": "Sequential", "batch": "Native batch",
              "layers-0": "Baseline", "layers-2": "V1", "layers-4": "R4",
              "layers-8": "R8", "layers-16": "R16"}
WINDOW_LABELS = {
    "service window": "Service window · includes startup and warm-up",
    "two requests (median)": "Per pair of requests · median",
    "decode token": "Per decode token",
    "process window": "Full process window · includes prefill",
    "inference window": "Model forward only · prefill + decode",
    "MindIE decode token (128 steps)": "Per decode token · 128 MindIE decode steps",
}


def _fmt(value, unit):
    if value is None:
        return "not collected"
    if unit == "calls":
        return f"{value:,.0f} calls"
    if unit == "event_ms":
        return f"{value:,.3f} ms accumulated HCCL event time"
    if unit == "logical_bytes":
        return f"{value:,.0f} B logical payload"
    return f"{value:,.3f}"


def print_metrics(rows, exp, source, samples=None):
    """Print the measured values and like-for-like changes used in the plot."""
    print(f"\nCommunication metrics — {TITLES[exp]}")
    print(f"Source: {source}")
    grouped = defaultdict(dict)
    for arm, rank, window, calls, event_ms, logical_bytes in rows:
        grouped[window, rank][arm] = (calls, event_ms, logical_bytes)

    for (window, rank), arms in sorted(grouped.items()):
        rank_label = "device" if exp == "experiment1" else "rank"
        print(f"\n{window} · {rank_label} {rank}")
        for arm, values in arms.items():
            calls, event_ms, logical_bytes = values
            print(f"  {ARM_LABELS.get(arm, arm)}: "
                  f"calls={_fmt(calls, 'calls')}; "
                  f"time={_fmt(event_ms, 'event_ms')}; "
                  f"payload={_fmt(logical_bytes, 'logical_bytes')}")

        baseline_arm = (REQUEST_ARMS[exp][0][0] if exp in REQUEST_ARMS else
                        {"experiment1": "baseline", "experiment2": "separate",
                         "experiment5": "layers-0"}[exp])
        base = arms.get(baseline_arm)
        if samples:
            paired = defaultdict(dict)
            for sample in samples:
                if sample[1] == rank and sample[2] == window:
                    paired[sample[6]][sample[0]] = sample[3:6]
            for arm in arms:
                if arm == baseline_arm:
                    continue
                changes = defaultdict(list)
                for pair_values in paired.values():
                    if baseline_arm not in pair_values or arm not in pair_values:
                        continue
                    for index, label in enumerate(("calls", "event_ms", "logical_bytes")):
                        before, after = pair_values[baseline_arm][index], pair_values[arm][index]
                        if before is not None and after is not None and before:
                            changes[label].append((after / before - 1) * 100)
                labels = {"calls": "calls", "event_ms": "accumulated event time",
                          "logical_bytes": "logical payload"}
                details = []
                for label, values in changes.items():
                    if values:
                        details.append(f"{labels[label]} {median(values):+.1f}% (n={len(values)} pairs)")
                        if label == "event_ms":
                            lower = sum(value < 0 for value in values)
                            details.append(f"{ARM_LABELS.get(arm,arm)} time lower in {lower}/{len(values)} pairs")
                if details:
                    print(f"  Median paired change vs {ARM_LABELS[baseline_arm]} → "
                          f"{ARM_LABELS[arm]}: " + "; ".join(details))
        elif base:
            for arm, values in arms.items():
                if arm == baseline_arm:
                    continue
                changes = []
                for index, label in enumerate(("calls", "event_ms", "logical_bytes")):
                    before, after = base[index], values[index]
                    if before is not None and after is not None:
                        delta = (after / before - 1) * 100 if before else float("nan")
                        metric_name = {"calls": "calls", "event_ms": "accumulated event time",
                                       "logical_bytes": "logical payload"}[label]
                        changes.append(f"{metric_name} {delta:+.1f}%")
                if changes:
                    print(f"  Change vs {ARM_LABELS.get(baseline_arm, baseline_arm)} → "
                          f"{ARM_LABELS.get(arm, arm)}: " + "; ".join(changes))

    if exp == "experiment2":
        sums = defaultdict(float)
        for arm, _, _, calls, _, _ in rows:
            sums[arm] += calls
        if sums["separate"]:
            pct = (sums["batch"] / sums["separate"] - 1) * 100
            print(f"\nBoth ranks combined: HCCL calls "
                  f"{sums['separate']:,.0f} → {sums['batch']:,.0f} ({pct:+.1f}%).")
        print("Event durations are summed profiler event times; events may overlap. "
              "They are not wall-clock latency or physical link bytes.")
        if samples and exp == "experiment2":
            by_rank_arm = defaultdict(list)
            for sample in samples:
                arm, rank, event_ms = sample[0], sample[1], sample[4]
                by_rank_arm[rank, arm].append(event_ms)
            print("Accumulated event-time range across matched pairs:")
            ranks=sorted({sample[1] for sample in samples})
            arms=("separate","batch") if exp=="experiment2" else (
                ("baseline","prefix_cache") if exp=="experiment1" else
                tuple(dict.fromkeys(sample[0] for sample in samples)))
            for rank in ranks:
                for arm in arms:
                    values = by_rank_arm[rank, arm]
                    if values:
                        print(f"  Rank {rank} {ARM_LABELS[arm]} (n={len(values)}): "
                              f"{min(values):,.3f}–{max(values):,.3f} ms")
    elif exp == "experiment1":
        print("Window includes service startup, warm-up, and measured requests; "
              "event durations may overlap and are not wall-clock latency.")
        if samples:
            for arm in ("baseline", "prefix_cache"):
                values=[sample[4] for sample in samples if sample[0]==arm]
                if values:
                    print(f"  {ARM_LABELS[arm]} window range (n={len(values)}): "
                          f"{min(values):,.3f}–{max(values):,.3f} ms")
    else:
        print("Decode-token rows are normalized by recorded decode steps. "
              "Profile-window HCCL totals cover the recorded initial decode steps, excluding prefill and model loading; "
              "event durations may overlap.")
        if samples:
            by_variant=defaultdict(list)
            for sample in samples:
                if sample[2].startswith('decode profile'):
                    by_variant[sample[0],sample[1]].append(sample[4])
            for (arm,rank),values in by_variant.items():
                print(f"  {ARM_LABELS.get(arm,arm)} rank {rank} decode-profile range "
                      f"(n={len(values)}): {min(values):,.3f}–{max(values):,.3f} ms")


def print_request_timing(run):
    """Report the request-inference timing logged by experiment 2 separately."""
    records = [json.loads(line.split("BATCH_CONTROL ", 1)[1])
               for line in (run / "run.log").read_text().splitlines()
               if "BATCH_CONTROL {" in line]
    if not records:
        return
    timings = defaultdict(list)
    for record in records:
        timings[record["arm"]].append(float(record["seconds"]))
    separate, batch = median(timings["separate"]), median(timings["batch"])
    change = (batch / separate - 1) * 100 if separate else float("nan")
    paired_changes = []
    for offset in range(0, len(records), 4):
        if offset + 3 >= len(records):
            break
        for separate_index, batch_index in ((0, 1), (3, 2)):
            before = float(records[offset + separate_index]["seconds"])
            after = float(records[offset + batch_index]["seconds"])
            if before:
                paired_changes.append((after / before - 1) * 100)
    print("\nRequest inference timing (PARunner.infer, two requests per invocation):")
    print(f"  separate={separate:.3f} s; native batch={batch:.3f} s; "
          f"change={change:+.1f}%")
    if paired_changes:
        lower = sum(value < 0 for value in paired_changes)
        print(f"  median paired change={median(paired_changes):+.1f}% "
              f"(batch lower in {lower}/{len(paired_changes)} pairs)")
    print("  This is inference timing, not HCCL event duration.")


def print_recomputation_timing(run):
    quality_paths=sorted(run.glob('round-*/quality.json'))
    if not quality_paths:
        raise ValueError(f'Missing output quality checks under {run}')
    print('\nOutput equivalence check:')
    for path in quality_paths:
        for record in json.loads(path.read_text()):
            status='PASS' if record['baseline_tokens_equal'] else 'FAIL'
            difference=record['first_difference_token']
            detail='' if difference is None else f'; first different output token {difference+1}'
            print(f"  {path.parent.name} {ARM_LABELS['layers-'+str(record['layers'])]}: {status}{detail}")
    if (run/'PRECISION_DIVERGENCE').exists():
        print('  Token sequence differs from Baseline; see metrics.csv for shared-prefix top-k logit error and winner margins.')
    elif (run/'QUALITY_FAILED').exists():
        print('  Rank output or collection integrity check failed.')
    for path in quality_paths:
        for record in json.loads(path.read_text()):
            print(f"  FP16 {ARM_LABELS['layers-'+str(record['layers'])]}: "
                  f"agreement={record.get('output_token_agreement_pct',''):.2f}% ; "
                  f"first differing token={record.get('first_differing_output_token')} ; "
                  f"shared-prefix compared positions={record.get('compared_common_prefix_logits_positions')} ; "
                  f"common candidate logit abs error max/mean="
                  f"{record.get('common_prefix_candidate_logit_abs_error_max')} / "
                  f"{record.get('common_prefix_candidate_logit_abs_error_mean')}")
    print("\nSum of model forward step times (prefill + decode; excludes loading and trace parsing):")
    values=defaultdict(list)
    for path in sorted(run.glob("round-*/layers-*/rank?.json")):
        row=json.loads(path.read_text())
        values[row["replicated_layers"],row["rank"]].append(row["inference_seconds"])
    for (layers,rank),times in values.items():
        print(f"  {ARM_LABELS[f'layers-{layers}']} rank {rank}: "
              f"median={median(times):.3f}s; range={min(times):.3f}–{max(times):.3f}s; n={len(times)}")
    print("  One round is a pipeline check, not evidence of repeatability.")


def historical_rows(exp, history, sample_rows=None):
    if exp == "experiment2":
        rows = read_csv(history / "20261129T141838Z/communication_summary.csv")
        for rank in (0, 1):
            rank_rows = [row for row in rows if int(row["rank"]) == rank]
            for arm in ("separate", "batch"):
                if sample_rows is not None:
                    for row in rank_rows:
                        sample_rows.append((arm, rank, "two requests (median)",
                                            float(row[f"{arm}_calls"]),
                                            float(row[f"{arm}_event_ms"]),
                                            float(row[f"{arm}_payload_bytes"]),
                                            (int(row["round"]) - 1) * 2 + int(row["matched_pair"]) - 1))
                values = [median(float(row[f"{arm}_{key}"]) for row in rank_rows)
                          for key in ("calls", "event_ms", "payload_bytes")]
                yield arm, rank, "two requests (median)", *values
    elif exp == "experiment1":
        rows = read_csv(history / "20261130T091135Z/communication_samples.csv")
        for arm in ("baseline", "prefix_cache"):
            values = [(float(row["calls"]), float(row["event_ms"]), None)
                      for row in rows if row["arm"] == arm]
            if sample_rows is not None:
                sample_rows.extend((arm, 1, "service window", *value, index)
                                   for index, value in enumerate(values))
            calls, ms, _ = zip(*values)
            yield arm, 1, "service window", median(calls), median(ms), None
    elif exp == "experiment5":
        rows = read_csv(history / "20261130T115912Z/communication_samples.csv")
        grouped = defaultdict(list)
        for row in rows:
            key = (row["arm"], int(row["device_or_rank"]), row["window"])
            values = tuple(float(row[field]) if row[field] else None for field in FIELDS[3:])
            grouped[key].append(values)
            if sample_rows is not None:
                sample_rows.append((*key, *values, int(row["pair_id"])))
        for key, values in grouped.items():
            yield *key, *(median(col) if col[0] is not None else None for col in zip(*values))



def plot(rows, exp, source, output, samples=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    panels = defaultdict(list)
    for arm, rank, window, *values in rows:
        for unit, value in zip(("Calls", "Event time (ms)", "Logical input (KiB)"), values):
            if value is not None:
                panels[window, unit].append((arm, rank, value / 1024 if unit.endswith("(KiB)") else value))
    if exp == 'experiment5':
        panels={key:entries for key,entries in panels.items()
                if not (key[0].startswith('decode profile') and key[1]=='Logical input (KiB)')}
    experiment2_callout = None
    if exp == "experiment2":
        # Payload is intentionally unchanged between arms; focus the chart on
        # the reliable call-count reduction and retain event time by rank.
        panels = {key: values for key, values in panels.items()
                  if key[1] != "Logical input (KiB)"}
        totals = defaultdict(float)
        for arm, _, _, calls, _, _ in rows:
            totals[arm] += calls
        separate, batch = totals["separate"], totals["batch"]
        reduction = (1 - batch / separate) * 100 if separate else 0
        experiment2_callout = (
            f"HCCL calls across both ranks: {separate:,.0f} → {batch:,.0f} "
            f"(−{reduction:.0f}%); payload per rank is unchanged"
        )
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ncols = 2 if len(panels) in (2, 4) else min(3, len(panels))
    nrows = (len(panels) + ncols - 1) // ncols
    extra_header = 1.0 if exp == "experiment2" else 0
    fig, axes = plt.subplots(nrows, ncols, figsize=((5.6 if nrows > 1 else 4.7) * ncols,
                                                    3.0 * nrows + 1.55 + extra_header),
                             squeeze=False, facecolor="#f4f7fb")
    fig.subplots_adjust(left=0.11 if ncols == 2 else 0.07, right=0.97, bottom=0.13,
                        top=1 - (2.25 if exp == "experiment2" else 1.48) / fig.get_figheight(),
                        wspace=0.35, hspace=0.65)
    colors = {0: "#245a9a", 1: "#138376"}
    rank_label = "Device" if exp == "experiment1" else "Rank"
    ranks = sorted({rank for entries in panels.values() for _, rank, _ in entries})
    fig.text(0.06, 1 - 0.32 / fig.get_figheight(), TITLES[exp],
             fontsize=21, weight="bold", color="#152b45", va="top")
    fig.text(0.06, 1 - 0.69 / fig.get_figheight(), source,
             fontsize=10, color="#435773", va="top")
    if experiment2_callout:
        fig.text(0.06, 1 - 0.98 / fig.get_figheight(), experiment2_callout,
                 fontsize=11, weight="bold", color="#138376", va="top")
    fig.legend(handles=[Patch(color=colors[rank], label=f"{rank_label} {rank}") for rank in ranks],
               loc="upper right", bbox_to_anchor=(0.97, 1 - 0.28 / fig.get_figheight()),
               ncol=len(ranks), frameon=False)
    ordered_panels = sorted(panels.items(), key=lambda panel: panel[0][0] != "decode token") if exp == 'experiment5' else list(panels.items())
    for ax, ((window, unit), entries) in zip(axes.flat, ordered_panels):
        arms = list(dict.fromkeys(arm for arm, _, _ in entries))
        width = 0.6 / len(ranks)
        for index, rank in enumerate(ranks):
            values = {arm: value for arm, entry_rank, value in entries if entry_rank == rank}
            positions = [arms.index(arm) + width * (index - (len(ranks) - 1) / 2)
                         for arm in values]
            bars = ax.bar(positions, list(values.values()), width * 0.9, color=colors[rank])
            if samples and unit == "Event time (ms)":
                for position, (arm, value) in zip(positions, values.items()):
                    observed = [row[4] for row in samples
                                if row[0] == arm and row[1] == rank and row[2] == window
                                and row[4] is not None]
                    if observed:
                        ax.errorbar(position, value,
                                    yerr=[[value - min(observed)], [max(observed) - value]],
                                    fmt="none", ecolor="#152b45", capsize=3,
                                    linewidth=1.1, zorder=4)
            labels = [f"{value:,.0f}" if value == int(value) else f"{value:,.3f}".rstrip("0")
                      for value in values.values()]
            ax.bar_label(bars, labels=labels, padding=4, fontsize=8, color="#152b45")
        ticks = [ARM_LABELS.get(arm, arm.removeprefix("layers-")) for arm in arms]
        ax.set_xticks(range(len(arms)), ticks)
        if all(arm.startswith("layers-") for arm in arms):
            ax.set_xlabel("Replicated MLP configuration")
        title = "HCCL calls per rank" if exp == "experiment2" and unit == "Calls" else (
            "Accumulated event time (ms)" if unit == "Event time (ms)" else unit)
        ax.set_title(title, loc="left", weight="bold", color="#152b45", pad=19)
        subtitle = WINDOW_LABELS.get(window, window + ' · prefill excluded')
        if samples and unit == "Event time (ms)":
            counts=defaultdict(int)
            for row in samples:
                if row[2]==window:
                    counts[row[0],row[1]]+=1
            subtitle += (' · whiskers show run min–max' if max(counts.values(),default=0)>1
                         else ' · one sample/config/rank')
        ax.text(0, 1.025, subtitle, transform=ax.transAxes,
                fontsize=8, color="#435773")
        ymax = max(value for _, _, value in entries)
        if samples and unit == "Event time (ms)":
            ymax = max(ymax, max(row[4] for row in samples
                                if row[2] == window and row[4] is not None))
        padding = 1.12 if samples and exp == "experiment2" and unit == "Event time (ms)" else 1.22
        ax.set_ylim(0, ymax * padding or 1)
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=unit == "Calls"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.4f}".rstrip("0").rstrip(".")))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ef")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c5d0de")
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#435773")
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--history", action="store_true", help="render the archived measurement")
    parser.add_argument("--run", type=Path, help="explicit completed run directory")
    parser.add_argument("--output-dir", type=Path, help="write CSV and PNG into this directory")
    args = parser.parse_args()
    name = EXPERIMENTS[args.experiment]
    if args.history:
        if args.run:
            parser.error("--history and --run are mutually exclusive")
        if args.experiment not in ("experiment1", "experiment2", "experiment5"):
            parser.error("--history supports experiments 1, 2 and 5")
        chart = (args.output_dir or ROOT / "plots") / f"{args.experiment}-history.png"
        chart.parent.mkdir(parents=True, exist_ok=True)
        samples = []
        rows = list(historical_rows(args.experiment, ROOT / "experiments" / name / "history",
                                    sample_rows=samples))
        source = "Historical archive · Ascend 310P3 · TP=2"
        print_metrics(rows, args.experiment, source, samples=samples)
        plot(rows, args.experiment, source, chart, samples=samples)
        print(chart)
        return
    if args.run:
        run = args.run.resolve()
    else:
        runs = sorted(p for p in (ROOT / "results").glob(name + "-*")
                      if re.fullmatch(r"\d{8}T\d{6}Z", p.name[len(name)+1:])
                      and (p / "COMPLETE").is_file())
        if not runs:
            parser.error(f"No completed run for {name} under {ROOT / 'results'}")
        run = runs[-1]
    if not (run / "COMPLETE").is_file():
        parser.error(f"{run} has no COMPLETE marker; check the launch log and profiler settings")
    print(f"Raw input: {run}", flush=True)
    data = (args.output_dir or ROOT / "resource/latest") / (name + ".csv")
    chart = (args.output_dir or ROOT / "plots") / (name + ".png")
    comparison = data.with_name(f"{args.experiment}-comparison.csv")
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        samples = []
        rows = list(extract(run, args.experiment, tmp, sample_rows=samples))
        print_metrics(rows, args.experiment, f"{run} · TP=2", samples=samples)
        if args.experiment == "experiment2":
            print_request_timing(run)
        elif args.experiment == "experiment5":
            print_recomputation_timing(run)
        with (tmp / data.name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("run", *FIELDS))
            writer.writerows((run.name, *r) for r in rows)
        write_comparisons(tmp / comparison.name,
                          list(comparisons(args.experiment, run, read_csv(tmp / data.name))))
        if samples:
            sample_output = data.with_name(data.stem + '-samples.csv')
            with (tmp / sample_output.name).open('w', newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(('run', *FIELDS, 'pair_id'))
                writer.writerows((run.name, *sample) for sample in samples)
        quality_note = (' · FP16 TOKEN DIVERGENCE MEASURED' if (run/'PRECISION_DIVERGENCE').exists()
                        else (' · OUTPUT CHECK FAILED' if (run/'QUALITY_FAILED').exists() else ''))
        plot(rows, args.experiment, f"Run {run.name} · TP=2{quality_note}",
             tmp / chart.name, samples=samples)
        outputs = (data, chart, sample_output, comparison) if samples else (data, chart, comparison)
        for dest in outputs:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, delete=False) as staged:
                staged_path = Path(staged.name)
            try:
                copyfile(tmp / dest.name, staged_path)
                staged_path.replace(dest)
            finally:
                staged_path.unlink(missing_ok=True)
            print(dest)


if __name__ == "__main__":
    main()
