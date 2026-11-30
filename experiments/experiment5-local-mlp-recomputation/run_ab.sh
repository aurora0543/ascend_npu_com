#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the local FP16 checkpoint directory}"
root=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$root/../.." && pwd)
command -v msprof >/dev/null || { echo "msprof missing; source tools/setup_env.sh" >&2; exit 2; }
rounds=${RECOMPUTATION_ROUNDS:-1}
[[ "$rounds" =~ ^[1-9][0-9]*$ ]] || { echo "RECOMPUTATION_ROUNDS must be positive" >&2; exit 2; }
mkdir -p "$repo/results"
out="$repo/results/experiment5-local-mlp-recomputation-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
echo "Results: $out"
bash "$repo/tools/record_run_metadata.sh" "$out" experiment5
{
    printf 'resolved_parameters=MODEL_DIR=%s ROUNDS=%s VARIANTS=0,2,4,8,16 TOKENS=%s\n' \
        "$MODEL_DIR" "$rounds" "${TOKENS:-160}"
    printf 'script_arguments='
    printf '%q ' "$@"
    printf '\norder=' 
} >> "$out/run_metadata.txt"
# Balanced, rotating order limits drift bias while keeping every variant represented
# in each round. The middle and last rounds use different rotations.
orders=("0 2 4 8 16" "16 8 4 2 0" "4 16 2 8 0" "8 0 16 4 2" "2 4 0 16 8")
for ((round=1; round<=rounds; round++)); do
    printf -v round_id '%02d' "$round"
    order=${orders[$(((round-1) % ${#orders[@]}))]}
    printf 'round_%s=%s\n' "$round_id" "$order" >> "$out/run_metadata.txt"
    for layers in $order; do
        arm="$out/round-$round_id/layers-$layers"
        mkdir -p "$arm/msprof"
        log="$arm/run.log"
        echo "Round $round_id, replicated layers $layers"
        python3 "$repo/tools/cleanup_stale_mindie_shm.py"
        msprof --output="$arm/msprof" --hccl=on --task-time=on \
            torchrun --standalone --nproc-per-node=2 "$root/run.py" --model "$MODEL_DIR" \
            --layers "$layers" --output "$arm" "$@" >"$log" 2>&1 || {
                tail -80 "$log" >&2
                exit 1
            }
        python3 "$repo/tools/cleanup_stale_mindie_shm.py"
        found_profile=0
        for prof in "$arm/msprof"/PROF_*; do
            [[ -d "$prof" ]] || continue
            found_profile=1
            msprof --export=on --output="$(realpath "$prof")" \
                >> "$arm/msprof/export.log" 2>&1 || {
                    cat "$arm/msprof/export.log" >&2
                    exit 1
                }
        done
        [[ $found_profile -eq 1 ]] || { echo "No profiler output under $arm/msprof" >&2; exit 1; }
        for rank in 0 1; do
            python3 - "$arm/rank$rank.json" "$layers" "$rank" <<'PY'
import json, sys
from pathlib import Path
row=json.loads(Path(sys.argv[1]).read_text())
if row['rank'] != int(sys.argv[3]) or row['replicated_layers'] != int(sys.argv[2]):
    raise SystemExit(f"Wrong rank or variant record: {sys.argv[1]}")
steps=row['decode_steps']
if steps < 1 or row['allreduce_calls'] != steps * (56-int(sys.argv[2])) or row['logical_input_bytes'] != row['allreduce_calls']*7168:
    raise SystemExit(f"Invalid decode communication counters: {sys.argv[1]}")
PY
        done
    done
done
python3 - "$out" "$rounds" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rounds=int(sys.argv[2])
for round_id in range(1,rounds+1):
    baseline=json.loads((root/f"round-{round_id:02d}/layers-0/rank0.json").read_text())["token_ids"]
    for layers in (0,2,4,8,16):
        for rank in (0,1):
            path=root/f"round-{round_id:02d}/layers-{layers}/rank{rank}.json"
            row=json.loads(path.read_text())
            print(path.relative_to(root), row["allreduce_calls"]/row["decode_steps"],
                  "AllReduce/token,", row["logical_input_bytes"]/row["decode_steps"], "B/token")
            if row["token_ids"] != baseline:
                raise SystemExit(f"Generated sequence differs within round: {path}")
PY
touch "$out/COMPLETE"
echo "Raw results: $out"
