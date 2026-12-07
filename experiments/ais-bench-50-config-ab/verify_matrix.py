"""Verify complete experiment coverage and recompute SLOs from raw AIS data."""
import hashlib
import itertools
import json
import math
import statistics
import sys
from pathlib import Path


def verify(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    assert manifest["status"] == "complete", "Matrix is still active"
    trials = manifest["trials"]
    assert all(t["status"] in {"complete", "failed"} for t in trials), "Pending/running trials remain"
    singles = {tuple(t["factors"]) for t in trials if t["phase"] == "single"}
    pairs = {tuple(t["factors"]) for t in trials if t["phase"] == "pair"}
    assert singles == {(f,) for f in "123456"}, "Single-treatment coverage is incomplete"
    assert pairs == set(itertools.combinations("123456", 2)), "Pair coverage is incomplete"
    assert sum(not t["factors"] for t in trials) >= 3, "Missing bracketing baseline trials"
    assert manifest["extension_planned"], "Positive combinations have not been considered"
    repo = Path(__file__).resolve().parents[2]
    reference = None
    checked = failures = 0
    for trial in trials:
        archive = repo / trial["archive"]
        saved = json.loads((archive / "trial.json").read_text())
        assert saved["status"] == trial["status"], f"Stale archived trial: {trial['id']}"
        assert (archive / "mindie.json").exists()
        assert (archive / "treatment.json").exists()
        assert (archive / "service_log.txt").exists()
        treatment = json.loads((archive / "treatment.json").read_text())
        assert treatment["factors"] == trial["factors"]
        config = json.loads((archive / "mindie.json").read_text())
        backend = config["BackendConfig"]
        model = backend["ModelDeployConfig"]["ModelConfig"][0]
        f = set(trial["factors"])
        assert backend["ScheduleConfig"]["maxBatchSize"] == (50 if "2" in f else 8)
        assert model["worldSize"] == (1 if "5" in f else 2)
        assert backend["npuDeviceIds"] == ([[0], [1]] if "5" in f else [[0, 1]])
        assert ("prefix_cache" in model.get("plugin_params", "")) == ("1" in f)
        meta = dict(line.split("=", 1) for line in (archive / "run_metadata.txt").read_text().splitlines() if "=" in line)
        assert meta["MINDIE_ASYNC_SCHEDULING_ENABLE"] == ("1" if "3" in f else "0")
        assert meta["ATB_USE_TILING_COPY_STREAM"] == ("1" if "6" in f else "0")
        if "4" in f:
            assert backend["ScheduleConfig"]["maxPrefillBatchSize"] == 2
            assert backend["ScheduleConfig"]["maxPrefillTokens"] == 2048
        if trial["status"] == "failed":
            assert trial.get("failure_reason"), "Failure needs an explanation and raw log"
            failures += 1
            continue
        assert trial["exit_code"] == 0 and trial["oom_delta"] == 0
        raw = json.loads((archive / "ais_bench_request_details.json").read_text())["requests"]
        assert len(raw["id"]) == len(set(raw["id"])) == 50
        assert all(raw["is_success"]) and not any(raw["is_empty"])
        assert set(raw["generate_tokens_len"]) == {128}
        peak = max(sum(s <= point < e for s, e in zip(raw["start_time"], raw["end_time"]))
                   for point in raw["start_time"])
        assert peak == trial["measured_max_concurrency"] == 50
        ttft = raw["prefill_latency"]
        tpot = [(e-first)/(count-1) for e, first, count in zip(raw["seq_latency"], ttft, raw["generate_tokens_len"])]
        assert all(math.isfinite(x) and x > 0 for x in ttft+tpot)
        metrics = json.loads((archive / "slo_summary.json").read_text())
        joint = sum(a <= 2000 and b <= 100 for a, b in zip(ttft, tpot))/50
        assert joint == metrics["both_pass_rate"] == trial["metrics"]["both_pass_rate"]
        for name, values in (("ttft_ms", ttft), ("tpot_ms", tpot)):
            expected_p95 = statistics.quantiles(values, n=100, method="inclusive")[94]
            assert abs(expected_p95-metrics[name]["p95"]) < 1e-6
            assert abs(statistics.mean(values)-metrics[name]["mean"]) < 1e-6
        assert trial["prompt_sha256"]
        if reference is None:
            reference = trial["prompt_sha256"]
        assert trial["prompt_sha256"] == reference, "Workload differs across treatments"
        checked += 1
    prompts = Path(manifest["history"]) / "prompts.jsonl"
    assert hashlib.sha256(prompts.read_bytes()).hexdigest() == reference
    assert any(t["phase"] == "validation" and t["status"] == "complete" for t in trials), "No positive configuration has been repeated"
    print(f"Verified six singles, all 15 pairs, bracketing baselines, {checked} valid raw-data trials and {failures} retained failures.")
    return dict(valid_trials=checked, retained_failures=failures, single_coverage=6, pair_coverage=15)


if __name__ == "__main__":
    verify(sys.argv[1])
