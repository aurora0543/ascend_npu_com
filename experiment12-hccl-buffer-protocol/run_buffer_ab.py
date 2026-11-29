"""Run interleaved Qwen TP=2 buffer controls and verify attention communicator evidence."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def verify(log, expected):
    requested = set(re.findall(rf"RESULT_CONFIG rank=([01]) hccl_buffer={expected}\b", log))
    created = set(re.findall(rf"TP_SUBCOMM_CONFIG group=\d+ rank=([01]) buffer={expected} ret=0 domain=(\S+)", log))
    attention = set(re.findall(r"QWEN_TP_ATTENTION requested=0 eligible=0 backend=hccl rank=([01]) domain=(\S+)", log))
    self_assigned = re.findall(r"TP_COMM_DOMAIN_ROUTE .*route=self-assigned global_comm=absent domain=(\S+)", log)
    if self_assigned and not created:
        raise ValueError("HCCL buffer was requested but this model used self-assigned domains "
                         f"without HcclCreateSubCommConfig: {sorted(set(self_assigned))}")
    linked = attention & created
    if requested != {"0", "1"} or {rank for rank, _ in linked} != requested or attention != linked:
        raise ValueError(f"Incomplete communicator evidence: requested={requested}, created={created}, attention={attention}")
    texts = re.findall(r"RESULT_TEXT run=1 ([^\n]+)", log)
    if len(texts) != 1:
        raise ValueError("Missing unique rank-0 output")
    return sorted(linked), texts[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(ROOT / "models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    configs = {size: HERE / "configs" / f"hccl_buffer_{size}.json" for size in (64, 128)}
    values = []
    for size, path in configs.items():
        doc = json.loads(path.read_text())
        if doc["llm"]["parallel_options"].pop("hccl_buffer") != size:
            raise ValueError(f"Unexpected buffer in {path}")
        values.append(doc)
    if values[0] != values[1]:
        raise ValueError("Configurations differ outside hccl_buffer")
    cmd = ["torchrun", "--standalone", "--nproc-per-node=2",
           str(ROOT / "experiment10-parallel-strategy/run_repeated.py"), "--model_path", args.model,
           "--tp", "2", "--pp", "1", "--max_batch_size", "1", "--max_input_length", "128",
           "--max_output_length", "16", "--input_texts", "Explain tensor parallelism briefly."]
    order = (64, 128, 128, 64)
    if args.dry_run:
        print(json.dumps(dict(order=order, command=cmd)))
        return
    overlay = os.environ.get("ATB_SPEED_HOME_PATH")
    if not overlay:
        parser.error("Source the patched overlay set_env.sh first")
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="buffer-ab-", dir=results))
    print(out, flush=True)
    expected_text = None
    for turn, size in enumerate(order):
        env = dict(os.environ, ATB_ROOT=overlay, BENCH_REPEAT="1", QWEN_TP_CHUNK2="0",
                   MINDIE_LOG_LEVEL="INFO", MINDIE_LOG_TO_STDOUT="1", LLM_CONFIG_PATH=str(configs[size]))
        path = out / f"{turn}-{size}.log"
        with path.open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        domains, text = verify(path.read_text(errors="replace"), size)
        if expected_text is None:
            expected_text = text
        elif text != expected_text:
            raise ValueError(f"Output changed in {path}")
        print(json.dumps(dict(turn=turn, size=size, domains=domains, log=str(path))))


if __name__ == "__main__":
    main()
