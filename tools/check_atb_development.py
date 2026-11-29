"""Hardware-independent checks for the ATB communication development handoff."""
import argparse
import ast
import importlib.util
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REVISION = "1c18b4b7b907b07025a79f9868c32a0f98c2a8a4"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Clean MindIE-LLM 3.1.0 checkout")
    args = parser.parse_args()
    fusion = ROOT / "experiment2-collective-fusion"
    priority = ROOT / "experiment3-communication-priority"
    chunk = ROOT / "experiment7-chunked-collectives"
    buffer = ROOT / "experiment12-hccl-buffer-protocol/run_buffer_ab.py"
    locality = ROOT / "experiment9-rank-locality/launch_rank_cpus.py"
    for path in (fusion / "run_batch_control.py", priority / "run_ready_order.py",
                 ROOT / "experiment10-parallel-strategy/run_repeated.py"):
        ast.parse(path.read_text(), str(path))
    order = load(priority / "ready_order.py").submission_order
    assert order(("bulk", "critical"), "fifo") == ("bulk", "critical")
    assert order(("bulk", "critical"), "critical-first") == ("critical", "bulk")
    assert load(locality).cpu_list("2,4-6") == {2, 4, 5, 6}
    verify = load(buffer).verify
    lines = []
    for rank in range(2):
        lines.extend([f"RESULT_CONFIG rank={rank} hccl_buffer=64",
                      f"TP_SUBCOMM_CONFIG group=2 rank={rank} buffer=64 ret=0 domain=mytp",
                      f"QWEN_TP_ATTENTION requested=0 eligible=0 backend=hccl rank={rank} domain=mytp"])
    log = "\n".join([*lines, "RESULT_TEXT run=1 ok"])
    assert verify(log, 64) == ([("0", "mytp"), ("1", "mytp")], "ok")
    for invalid in (log.replace("ret=0", "ret=1"), log.replace("group=2 rank=1", "group=2 rank=0"),
                    log.replace("backend=hccl rank=1 domain=mytp", "backend=hccl rank=1 domain=other")):
        try:
            verify(invalid, 64)
        except ValueError:
            continue
        raise AssertionError("Accepted mismatched communicator")
    subprocess.run(["bash", "-n", str(chunk / "run_model_chunk_ab.sh")], check=True)
    subprocess.run(["python3", str(buffer), "--dry-run"], check=True)
    if args.upstream:
        git = ["git", "-C", str(args.upstream)]
        if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
            raise ValueError("Wrong upstream revision")
        subprocess.run([*git, "apply", "--check", str(chunk / "mindie-3.1.0-attention-chunk2.patch")], check=True)
    print("Offline checks passed.")


if __name__ == "__main__":
    main()
