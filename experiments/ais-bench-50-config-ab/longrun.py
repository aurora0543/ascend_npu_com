"""Checkpointed, sequential overnight AIS-Bench experiment matrix."""
import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from profiles import DESCRIPTIONS

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def oom_count(path):
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    return None


def archive_trial(trial, history):
    source = Path(trial["result_dir"])
    target = history / "trials" / trial["id"]
    target.mkdir(parents=True, exist_ok=True)
    names = ["mindie.json", "ais_bench_50.py", "treatment.json", "run_metadata.txt",
             "request_metrics.csv", "slo_summary.json", "metrics.txt",
             "memory_before.txt", "memory_after.txt", "COMPLETE", "FAILED"]
    for name in names:
        if (source / name).exists():
            shutil.copyfile(source / name, target / name)
    for source_name, dest_name in (("ais_bench.log", "benchmark_log.txt"),
                                   ("mindie.log", "service_log.txt")):
        if (source / source_name).exists():
            shutil.copyfile(source / source_name, target / dest_name)
    details = list((source / "ais_bench").rglob("*_details.json"))
    if len(details) == 1:
        shutil.copyfile(details[0], target / "ais_bench_request_details.json")
        summary = details[0].with_name(details[0].name.replace("_details.json", ".json"))
        if summary.exists():
            shutil.copyfile(summary, target / "ais_bench_summary.json")
    if (source / "prompts.jsonl").exists():
        prompt = (source / "prompts.jsonl").read_bytes()
        shared = history / "prompts.jsonl"
        if shared.exists() and shared.read_bytes() != prompt:
            raise ValueError("Workload changed during the matrix")
        shared.write_bytes(prompt)
        trial["prompt_sha256"] = hashlib.sha256(prompt).hexdigest()
    trial["archive"] = str(target.relative_to(REPO))
    atomic_json(target / "trial.json", trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (args.run_dir or REPO / "results" / f"ais-bench-50-longrun-{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    driver_lock = (run_dir / "driver.lock").open("w")
    try:
        fcntl.flock(driver_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"A live matrix driver already holds {run_dir}")
    pid_file = run_dir / "driver.pid"
    if pid_file.exists():
        old_pid = int(pid_file.read_text().strip())
        proc = Path("/proc", str(old_pid))
        if old_pid != os.getpid() and proc.exists():
            try:
                stat = (proc / "stat").read_text()
                live = stat[stat.rfind(")")+2] != "Z"
                is_driver = b"longrun.py" in (proc / "cmdline").read_bytes()
            except OSError:
                live = is_driver = False
            if live and is_driver:
                raise SystemExit(f"Matrix driver PID {old_pid} is still live; observe it instead of restarting")
    checkpoint = run_dir / "manifest.json"
    if checkpoint.exists():
        manifest = json.loads(checkpoint.read_text())
    else:
        history = HERE / "history" / stamp
        manifest = dict(started_utc=utc_now(), status="running", run_dir=str(run_dir),
                        history=str(history), treatments=DESCRIPTIONS, trials=[], extension_planned=False)
        def add(factors, phase, label):
            number = len(manifest["trials"]) + 1
            profile = "+".join(factors) or "baseline"
            manifest["trials"].append(dict(id=f"{number:03d}-{label}", profile=profile,
                                           factors=list(factors), phase=phase, status="pending"))
        add((), "baseline", "baseline-start")
        for f in "123456":
            add((f,), "single", f"single-{f}")
        for pair in itertools.combinations("123456", 2):
            add(pair, "pair", "pair-" + "-".join(pair))
        add((), "baseline", "baseline-end")
    history = Path(manifest["history"])
    history.mkdir(parents=True, exist_ok=True)
    if not (history / "platform.json").exists():
        packages = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                    if any(key in d.metadata.get("Name", "").lower()
                           for key in ("ais-bench", "ais_bench", "torch", "transformers", "mindie", "mmengine"))}
        model_path = Path(os.environ.get("MODEL_DIR", str(REPO / "models/Qwen2.5-7B-Instruct")))
        atomic_json(history / "platform.json", dict(
            platform=platform.platform(), python=platform.python_version(), packages=packages,
            npu_mapping=subprocess.check_output(["npu-smi", "info", "-m"], text=True),
            model_name=os.environ.get("MODEL_NAME", model_path.name),
            model_config=json.loads((model_path / "config.json").read_text()),
            service_path=os.environ.get("MINDIE_SERVICE_ROOT", "/usr/local/Ascend/mindie/3.1.0/mindie-service"),
            raw_directory=str(run_dir), scope="real streaming inference; no communication profiler"))
    (run_dir / "driver.pid").write_text(str(os.getpid()) + "\n")
    stop_heartbeat = threading.Event()

    def save():
        manifest["updated_utc"] = utc_now()
        atomic_json(checkpoint, manifest)
        atomic_json(history / "manifest.json", manifest)
        report_args = [sys.executable, str(HERE / "longrun_report.py"), str(checkpoint)]
        if os.environ.get("AIS_BENCH_REPORT_PATH"):
            report_args.extend(["--report", os.environ["AIS_BENCH_REPORT_PATH"]])
        if os.environ.get("AIS_BENCH_COMPARISON_PATH"):
            report_args.extend(["--comparison", os.environ["AIS_BENCH_COMPARISON_PATH"]])
        subprocess.run(report_args,
                       cwd=REPO, check=True)

    def heartbeat():
        while not stop_heartbeat.wait(60):
            atomic_json(run_dir / "heartbeat.json", dict(
                utc=utc_now(), driver_pid=os.getpid(), current_trial=manifest.get("current_trial"),
                completed=sum(t["status"] in {"complete", "failed"} for t in manifest["trials"]),
                planned=len(manifest["trials"])))

    threading.Thread(target=heartbeat, daemon=True).start()
    save()
    index = 0
    try:
        while True:
            if index >= len(manifest["trials"]):
                if manifest["extension_planned"]:
                    break
                # Repeat the best measured pairs; keep all attempts in the report.
                candidates = [t for t in manifest["trials"] if t["phase"] == "pair"
                              and t["status"] == "complete" and t.get("metrics", {}).get("success") == 50
                              and t["metrics"].get("both_pass_rate", 0) > 0]
                candidates.sort(key=lambda t: (-t["metrics"]["both_pass_rate"],
                                               t["metrics"]["tpot_ms"]["p95"],
                                               t["metrics"]["ttft_ms"]["p95"]))
                def extend(factors, phase, label):
                    number = len(manifest["trials"]) + 1
                    manifest["trials"].append(dict(id=f"{number:03d}-{label}",
                        profile="+".join(factors) or "baseline", factors=list(factors),
                        phase=phase, status="pending"))
                for rank, candidate in enumerate(candidates[:3]):
                    extend(candidate["factors"], "validation", f"validate-pair-{rank+1}")
                if candidates:
                    best = candidates[0]["factors"]
                    extend(best, "validation", "best-pair-repeat")
                    for extra in ("3", "6"):
                        if extra not in best:
                            factors = sorted([*best, extra])
                            extend(factors, "combination", "triple-" + "-".join(factors))
                extend(list("123456"), "combination", "all-six")
                extend((), "baseline", "baseline-final")
                manifest["extension_planned"] = True
                save()
                continue
            trial = manifest["trials"][index]
            index += 1
            if trial["status"] in {"complete", "failed"}:
                continue
            if trial["status"] == "running":
                # Preserve a stopped driver's partial output; never mix two
                # AIS-Bench timestamps in a single resumed request summary.
                previous = dict(trial)
                attempt = trial.get("attempt", 1)
                previous.update(id=f"{trial['id']}-interrupted-{attempt}", status="failed",
                                failure_reason="driver interrupted; retained separately before retry")
                if "result_dir" in previous:
                    archive_trial(previous, history)
                manifest.setdefault("interrupted_attempts", []).append(previous)
                trial["attempt"] = attempt+1
                for key in ("metrics", "exit_code", "archive", "failure_reason", "finished_utc"):
                    trial.pop(key, None)
            folder = trial["id"] if trial.get("attempt", 1) == 1 else f"{trial['id']}-attempt-{trial['attempt']}"
            result = run_dir / "trials" / folder
            result.mkdir(parents=True, exist_ok=True)
            trial.update(status="running", started_utc=utc_now(), result_dir=str(result))
            manifest["current_trial"] = trial["id"]
            save()
            print(f"{utc_now()} START {trial['id']} factors={trial['profile']}", flush=True)
            env = os.environ.copy()
            env.update(AIS_BENCH_WORK_DIR=str(result), AIS_BENCH_OUTPUT_TOKENS="128", STARTUP_TIMEOUT="420")
            before_time = time.monotonic()
            with (result / "launcher_log.txt").open("w") as log:
                process = subprocess.Popen(["bash", str(HERE / "run_profile.sh"), trial["profile"]],
                                           cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    code = process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    code = 124
                    trial["failure_reason"] = "trial timeout"
            trial.update(exit_code=code, finished_utc=utc_now(),
                         elapsed_s=round(time.monotonic()-before_time, 2))
            summary = result / "slo_summary.json"
            if summary.exists():
                trial["metrics"] = json.loads(summary.read_text())
            before, after = oom_count(result / "memory_before.txt"), oom_count(result / "memory_after.txt")
            trial["oom_delta"] = after-before if before is not None and after is not None else None
            details = list((result / "ais_bench").rglob("*_details.json"))
            if len(details) == 1:
                data = json.loads(details[0].read_text())["requests"]
                starts, ends = data["start_time"], data["end_time"]
                events = sorted([(s, 1) for s in starts] + [(e, -1) for e in ends])
                concurrency = peak = 0
                for _, delta in events:
                    concurrency += delta
                    peak = max(peak, concurrency)
                trial["measured_max_concurrency"] = peak
            metrics = trial.get("metrics", {})
            valid = (code == 0 and metrics.get("requests") == 50 and metrics.get("success") == 50
                     and trial["oom_delta"] == 0 and trial.get("measured_max_concurrency") == 50
                     and metrics.get("output_tokens_min") == metrics.get("output_tokens_max") == 128)
            trial["status"] = "complete" if valid else "failed"
            if not valid and "failure_reason" not in trial:
                trial["failure_reason"] = "exit, success count, concurrency, token count or OOM validation failed; inspect raw artifacts"
            archive_trial(trial, history)
            save()
            print(f"{utc_now()} END {trial['id']} {trial['status']} exit={code} "
                  f"joint={metrics.get('both_pass_rate')} oom_delta={trial['oom_delta']}", flush=True)
        manifest.update(status="complete", finished_utc=utc_now(), current_trial=None)
        save()
        atomic_json(run_dir / "heartbeat.json", dict(utc=utc_now(), status="complete",
                    driver_pid=os.getpid(), current_trial=None,
                    completed=len(manifest["trials"]), planned=len(manifest["trials"])))
        report_path = os.environ.get("AIS_BENCH_REPORT_PATH", str(REPO / "AIS_BENCH_50_REPORT.md"))
        print(f"Finished matrix. Report: {report_path}", flush=True)
    finally:
        stop_heartbeat.set()


if __name__ == "__main__":
    main()
