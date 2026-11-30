"""Extract a completed A/B run to a table and draw its communication metrics."""
import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {p.name.split("-")[0]: p.name for p in (ROOT / "experiments").iterdir() if p.is_dir()}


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
    return sum(int(r["count"]) for r in rows), sum(float(r["total_time_ns"]) for r in rows) / 1e6


def extract(run, exp, tmp):
    if exp == "experiment1":
        for arm in ("baseline", "prefix_cache"):
            calls, ms = hccl(run / f"{arm}_msprof", 1, tmp)
            yield arm, 1, "service window", calls, ms, None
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
            samples = defaultdict(list)
            for arm in order:
                pair = [next(events) for _ in range(2 if arm == "separate" else 1)]
                samples[arm].append([sum(float(r[k]) for r in pair)
                                     for k in ("calls", "event_ms", "logical_bytes")])
            for arm, values in samples.items():
                yield arm, rank, "two requests (median)", *map(median, zip(*values))
    else:
        for layers in (0, 2, 4, 8, 16):
            arm = f"layers-{layers}"
            for rank in (0, 1):
                record = json.loads((run / arm / f"rank{rank}.json").read_text())
                steps = record["decode_steps"]
                if steps <= 0 or record["rank"] != rank or record["replicated_layers"] != layers:
                    raise ValueError(f"Invalid decode record: {arm}, rank {rank}")
                yield (arm, rank, "decode token", record["allreduce_calls"] / steps,
                       None, record["logical_input_bytes"] / steps)
                calls, ms = hccl(run / arm / "msprof", rank, tmp)
                yield arm, rank, "process window", calls, ms, None


FIELDS = ("arm", "device_or_rank", "window", "calls", "event_ms", "logical_bytes")


TITLES = {
    "experiment1": "Prefix caching",
    "experiment2": "Native request batching",
    "experiment5": "Local MLP recomputation",
}
ARM_LABELS = {"baseline": "Baseline", "prefix_cache": "Prefix cache",
              "separate": "Sequential", "batch": "Native batch"}
WINDOW_LABELS = {
    "service window": "Service window · includes startup and warm-up",
    "two requests (median)": "Per pair of requests · median",
    "decode token": "Per decode token",
    "process window": "Full process window · includes prefill",
    "MindIE decode token (128 steps)": "Per decode token · 128 MindIE decode steps",
}


def historical_rows(exp, history):
    if exp == "experiment1":
        rows = read_csv(history / "20261128T110929Z/communication_summary.csv")
        for arm in ("baseline", "prefix_cache"):
            calls = sum(int(row[f"{arm}_occurrences"]) for row in rows)
            event_ms = sum(float(row[f"{arm}_total_ms"]) for row in rows)
            yield arm, 1, "service window", calls, event_ms, None
    elif exp == "experiment2":
        rows = read_csv(history / "20261129T141838Z/communication_summary.csv")
        for rank in (0, 1):
            rank_rows = [row for row in rows if int(row["rank"]) == rank]
            for arm in ("separate", "batch"):
                values = [median(float(row[f"{arm}_{key}"]) for row in rank_rows)
                          for key in ("calls", "event_ms", "payload_bytes")]
                yield arm, rank, "two requests (median)", *values
    else:
        for layers, label in [(0, "baseline"), (4, "r4"), (8, "r8"), (16, "r16")]:
            rows = json.loads((history / "profiles" / label / "device_hccl.json").read_text())
            for row in rows:
                if not row["complete"]:
                    raise ValueError(f"Incomplete archived profile for {label}")
                calls = row["allreduce_ops"] / row["decode_steps"]
                yield (f"layers-{layers}", row["device"], "MindIE decode token (128 steps)",
                       calls, row["device_allreduce_ms_per_token"], None)


def plot(rows, exp, source, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    panels = defaultdict(list)
    for arm, rank, window, *values in rows:
        for unit, value in zip(("Calls", "Event time (ms)", "Logical input (KiB)"), values):
            if value is not None:
                panels[window, unit].append((arm, rank, value / 1024 if unit.endswith("(KiB)") else value))
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ncols = 2 if len(panels) in (2, 4) else len(panels)
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=((5.6 if nrows > 1 else 4.7) * ncols, 3.0 * nrows + 1.55),
                             squeeze=False, facecolor="#f4f7fb")
    fig.subplots_adjust(left=0.11 if ncols == 2 else 0.07, right=0.97, bottom=0.13,
                        top=1 - 1.48 / fig.get_figheight(), wspace=0.35, hspace=0.65)
    colors = {0: "#245a9a", 1: "#138376"}
    rank_label = "Device" if exp == "experiment1" else "Rank"
    ranks = sorted({rank for entries in panels.values() for _, rank, _ in entries})
    fig.text(0.06, 1 - 0.32 / fig.get_figheight(), TITLES[exp],
             fontsize=21, weight="bold", color="#152b45", va="top")
    fig.text(0.06, 1 - 0.69 / fig.get_figheight(), source,
             fontsize=10, color="#435773", va="top")
    fig.legend(handles=[Patch(color=colors[rank], label=f"{rank_label} {rank}") for rank in ranks],
               loc="upper right", bbox_to_anchor=(0.97, 1 - 0.28 / fig.get_figheight()),
               ncol=len(ranks), frameon=False)
    ordered_panels = sorted(panels.items(), key=lambda panel: panel[0][0] == "process window")
    for ax, ((window, unit), entries) in zip(axes.flat, ordered_panels):
        arms = list(dict.fromkeys(arm for arm, _, _ in entries))
        width = 0.6 / len(ranks)
        for index, rank in enumerate(ranks):
            values = {arm: value for arm, entry_rank, value in entries if entry_rank == rank}
            positions = [arms.index(arm) + width * (index - (len(ranks) - 1) / 2)
                         for arm in values]
            bars = ax.bar(positions, list(values.values()), width * 0.9, color=colors[rank])
            labels = [f"{value:,.0f}" if value == int(value) else f"{value:,.3f}".rstrip("0")
                      for value in values.values()]
            ax.bar_label(bars, labels=labels, padding=4, fontsize=8, color="#152b45")
        ticks = [ARM_LABELS.get(arm, arm.removeprefix("layers-")) for arm in arms]
        ax.set_xticks(range(len(arms)), ticks)
        if all(arm.startswith("layers-") for arm in arms):
            ax.set_xlabel("Replicated MLP layers")
        ax.set_title(unit, loc="left", weight="bold", color="#152b45", pad=19)
        ax.text(0, 1.025, WINDOW_LABELS[window], transform=ax.transAxes,
                fontsize=8, color="#435773")
        ax.set_ylim(0, max(value for _, _, value in entries) * 1.22 or 1)
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=unit == "Calls"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.4f}".rstrip("0").rstrip(".")))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ef")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c5d0de")
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#435773")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--history", action="store_true", help="render the archived measurement")
    args = parser.parse_args()
    name = EXPERIMENTS[args.experiment]
    if args.history:
        chart = ROOT / "plots/history" / f"{args.experiment}.png"
        chart.parent.mkdir(parents=True, exist_ok=True)
        rows = list(historical_rows(args.experiment, ROOT / "experiments" / name / "history"))
        plot(rows, args.experiment, "Historical measurement · Ascend 310P3 · TP=2", chart)
        print(chart)
        return
    runs = sorted(p for p in (ROOT / "results").glob(name + "-*")
                  if re.fullmatch(r"\d{8}T\d{6}Z", p.name[len(name)+1:]) and (p / "COMPLETE").is_file())
    if not runs:
        parser.error(f"No completed run for {name} under {ROOT / 'results'}")
    run = runs[-1]
    print(f"Raw input: {run}", flush=True)
    data = ROOT / "resource/latest" / (name + ".csv")
    chart = ROOT / "plots" / (name + ".png")
    with TemporaryDirectory(dir=ROOT) as temp:
        tmp = Path(temp)
        rows = list(extract(run, args.experiment, tmp))
        with (tmp / data.name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("run", *FIELDS))
            writer.writerows((run.name, *r) for r in rows)
        plot(rows, args.experiment, f"Run {run.name[len(name)+1:]} · TP=2", tmp / chart.name)
        for dest in (data, chart):
            dest.parent.mkdir(parents=True, exist_ok=True)
            (tmp / dest.name).replace(dest)
            print(dest)


if __name__ == "__main__":
    main()
