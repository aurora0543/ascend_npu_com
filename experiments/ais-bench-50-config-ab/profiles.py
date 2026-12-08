"""Real service treatments for the independent AIS-Bench 50 experiment."""
import json
import os
from pathlib import Path

FACTORS = {
    "1": "experiment1-prefix-cache",
    "2": "experiment2-batching",
    "3": "experiment3-async-scheduling",
    "4": "experiment4-prefill-budget",
    "5": "experiment5-dp2",
    "6": "experiment6-dual-stream",
}
DESCRIPTIONS = {
    "1": "前缀缓存：plugin_type=prefix_cache",
    "2": "服务合批：maxBatchSize=50",
    "3": "异步流水线：MINDIE_ASYNC_SCHEDULING_ENABLE=1（替代旧 DAP）",
    "4": "预填充预算：batch=2、tokens=2048（替代旧分块 collective）",
    "5": "双单卡副本：2 实例、worldSize=1（替代旧局部 MLP 复制）",
    "6": "ATB 双 stream：ATB_USE_TILING_COPY_STREAM=1（不等同于通信双缓冲）",
}


def parse_factors(profile):
    profile = {
        "prefix-cache-tp2": "1",
        "dynamic-batch-tp2": "2",
        "baseline-tp2": "baseline",
        "baseline-single": "baseline",
    }.get(profile, profile)
    if profile == "baseline":
        return ()
    if profile == "combined":
        return ("1", "2")
    if profile == "experiment6-async-batching":
        return ("2", "3")
    reverse = {name: key for key, name in FACTORS.items()}
    factors = []
    for token in profile.split("+"):
        key = token if token in FACTORS else reverse.get(token)
        if key is None or key in factors:
            raise ValueError(f"Unknown or repeated factor in {profile!r}: {token}")
        factors.append(key)
    return tuple(sorted(factors))


def prepare(profile, result, model_dir, port, root, output_tokens, concurrency=50):
    factors = parse_factors(profile)
    result, root = Path(result), Path(root)
    cfg = json.loads((root / "experiments/experiment1-prefix-cache/configs/baseline.json").read_text())
    cfg["ServerConfig"].update(port=int(port), managementPort=int(port)+1,
                              metricsPort=int(port)+2, httpsEnabled=False)
    backend = cfg["BackendConfig"]
    devices = [int(item) for item in os.environ.get("AIS_BENCH_DEVICE_IDS", "0,1").split(",")]
    backend["npuDeviceIds"] = [devices]
    model = backend["ModelDeployConfig"]["ModelConfig"][0]
    model_name = "deepseek_r1_distill_qwen_14b" if "DeepSeek-R1-Distill-Qwen-14B" in str(model_dir) else "qwen25_7b"
    model.update(modelName=model_name, modelWeightPath=str(Path(model_dir).resolve()),
                 worldSize=len(devices), backendType="atb", trustRemoteCode=False)
    if "1" in factors:
        model["plugin_params"] = json.dumps({"plugin_type": "prefix_cache"}, separators=(",", ":"))
    schedule = backend["ScheduleConfig"]
    if "2" in factors:
        schedule["maxBatchSize"] = 50
    if "4" in factors:
        schedule.update(maxPrefillBatchSize=2, maxPrefillTokens=2048)
    if "5" in factors:
        backend.update(modelInstanceNumber=2, npuDeviceIds=[[0], [1]])
        model["worldSize"] = 1
    config_path = result / "mindie.json"
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    config_path.chmod(0o640)
    prefix = " ".join(["network"] * 128)
    with (result / "prompts.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(int(concurrency)):
            prompt = f"Context: {prefix}. Request {i+1}: Repeat network 100 times, separated by spaces."
            stream.write(json.dumps({"question": prompt}, ensure_ascii=False) + "\n")
    template = (root / "experiments/ais-bench-50-config-ab/ais_bench_50.py").read_text()
    template = template.replace('abbr="mindie-qwen25-7b-tp2", path=model_dir, model="qwen25_7b"',
                                f'abbr="mindie-{model_name}-tp{len(devices)}", path=model_dir, model="{model_name}"')
    template = template.replace("batch_size=50", f"batch_size={int(concurrency)}")
    for marker, value in (("\"__MODEL_DIR__\"", json.dumps(str(Path(model_dir).resolve()))),
                          ("\"__DATA_PATH__\"", json.dumps(str((result / "prompts.jsonl").resolve()))),
                          ("__PORT__", str(port)), ("__OUTPUT_TOKENS__", str(output_tokens))):
        template = template.replace(marker, value)
    (result / "ais_bench_50.py").write_text(template)
    (result / "treatment.json").write_text(json.dumps({
        "profile": profile, "factors": factors,
        "changes": [DESCRIPTIONS[f] for f in factors],
        "environment": {
            "MINDIE_ASYNC_SCHEDULING_ENABLE": "1" if "3" in factors else "0",
            "ATB_USE_TILING_COPY_STREAM": "1" if "6" in factors else "0",
        },
    }, ensure_ascii=False, indent=2) + "\n")
    (result / "run_metadata.txt").write_text(
        f"profile={profile}\nfactors={'+'.join(factors)}\nconcurrency={int(concurrency)}\n"
        f"output_token_cap={output_tokens}\nexported_metrics=TTFT,TPOT,SLO\nHCCL settings=MindIE defaults\n")


if __name__ == "__main__":
    import sys
    prepare(*sys.argv[1:7], concurrency=int(sys.argv[7]) if len(sys.argv) > 7 else 50)
