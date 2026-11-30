#!/usr/bin/env python3
"""Run the small, deterministic two-rank HCCL proxy experiments."""

import argparse
import os
import sys
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANN_ENV = Path(os.getenv("CANN_ENV", "/usr/local/Ascend/cann-9.0.1/set_env.sh"))
ATB_ENV = Path(os.getenv("ATB_ENV", "/usr/local/Ascend/atb-models/set_env.sh"))
EXPERIMENTS = {
    "2": ["experiments/experiment2-collective-fusion/benchmark_fusion.py", "--warmup", "3", "--iterations", "10"],
    "2-int8": ["experiments/experiment2-collective-fusion/benchmark_int8_reduce.py", "--elements", "262144",
               "--scale", "0.001", "--warmup", "3", "--iterations", "10"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="2,2-int8", help="comma-separated proxy IDs (2, 2-int8)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--master-port", type=int, default=29680)
    args = parser.parse_args()

    selected = [item.strip() for item in args.only.split(",") if item.strip()]
    unknown = set(selected) - EXPERIMENTS.keys()
    if unknown:
        parser.error(f"unsupported proxy experiment(s): {','.join(sorted(unknown))}")
    if not args.dry_run and not (CANN_ENV.is_file() and ATB_ENV.is_file()):
        parser.error(f"environment setup missing: {CANN_ENV} or {ATB_ENV}")

    run_dir = ROOT / "results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_proxies")
    if not args.dry_run:
        run_dir.parent.mkdir(exist_ok=True)
        run_dir.mkdir()
    for offset, exp_id in enumerate(selected):
        script, *script_args = EXPERIMENTS[exp_id]
        argv = ["torchrun", "--standalone", "--nnodes=1", "--nproc-per-node=2",
                f"--master-port={args.master_port + offset}", str(ROOT / script), *script_args]
        shell_command = f"source {shlex.quote(str(CANN_ENV))} && source {shlex.quote(str(ATB_ENV))} && exec " + \
            " ".join(shlex.quote(part) for part in argv)
        log_path = run_dir / f"experiment_{exp_id}.log"
        print(f"experiment {exp_id}: {' '.join(argv)} -> {log_path}", flush=True)
        if args.dry_run:
            continue
        env = os.environ.copy()
        env.update({"ASCEND_RT_VISIBLE_DEVICES": args.devices, "BIND_CPU": "0",
                    "RESERVED_MEMORY_GB": "3", "HCCL_BUFFSIZE": "120"})
        with log_path.open("w") as log:
            proc = subprocess.run([sys.executable, ROOT / "tools/guard_run.py", "-lc", shell_command], cwd=ROOT, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, check=False)
        if proc.returncode:
            print(f"experiment {exp_id} failed with exit code {proc.returncode}; see {log_path}", flush=True)
            raise SystemExit(proc.returncode)
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
