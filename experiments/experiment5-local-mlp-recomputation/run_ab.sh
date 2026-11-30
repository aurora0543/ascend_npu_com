#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT
: "${MODEL_DIR:?Set MODEL_DIR to the local FP16 checkpoint directory}"
root=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$root/../.." && pwd)
[[ -f "$MODEL_DIR/config.json" ]] || { echo "Missing model config: $MODEL_DIR/config.json" >&2; exit 2; }
command -v torchrun >/dev/null || { echo "torchrun missing" >&2; exit 2; }
command -v timeout >/dev/null || { echo "timeout command missing" >&2; exit 2; }
variant_timeout=${VARIANT_TIMEOUT:-300}
[[ "$variant_timeout" =~ ^[1-9][0-9]*$ ]] || { echo "VARIANT_TIMEOUT must be positive seconds" >&2; exit 2; }
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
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
    printf '\nprofiler=per-rank torch_npu Level0; jit_compile=False; VARIANT_TIMEOUT=%s\n' "$variant_timeout"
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
        mkdir -p "$arm"
        log="$arm/run.log"
        echo "Round $round_id, replicated layers $layers"
        timeout --foreground --signal=TERM --kill-after=10s "$variant_timeout" \
            torchrun --standalone --nproc-per-node=2 "$root/run.py" --model "$MODEL_DIR" \
            --layers "$layers" --output "$arm" --profile "$@" >"$log" 2>&1 || {
                echo "Variant failed or exceeded ${variant_timeout}s: $arm" >&2
                touch "$out/FAILED"
                tail -80 "$log" >&2
                exit 1
            }
        python3 "$repo/tools/trace_metrics.py" "$arm/profiler" --expected 1 \
            --output "$arm/trace_metrics.csv"
        for rank in 0 1; do
            python3 - "$arm/rank$rank.json" "$layers" "$rank" <<'PY'
import csv, json, sys
from pathlib import Path
row=json.loads(Path(sys.argv[1]).read_text())
if row['rank'] != int(sys.argv[3]) or row['replicated_layers'] != int(sys.argv[2]):
    raise SystemExit(f"Wrong rank or variant record: {sys.argv[1]}")
steps=row['decode_steps']
if steps < 1 or row['allreduce_calls'] != steps * (56-int(sys.argv[2])) or row['logical_input_bytes'] != row['allreduce_calls']*7168:
    raise SystemExit(f"Invalid decode communication counters: {sys.argv[1]}")
traces=list(csv.DictReader((Path(sys.argv[1]).parent/'trace_metrics.csv').open()))
trace=next(item for item in traces if int(item['rank'])==row['rank'])
expected=row['profile_steps']*(56-int(sys.argv[2]))
if int(trace['calls']) != expected or float(trace['event_ms']) <= 0:
    raise SystemExit(f"Incomplete profiler events: {trace}; expected {expected} calls")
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
    quality=[]
    for layers in (0,2,4,8,16):
        rank_records=[]
        for rank in (0,1):
            path=root/f"round-{round_id:02d}/layers-{layers}/rank{rank}.json"
            row=json.loads(path.read_text())
            rank_records.append(row)
            print(path.relative_to(root), row["allreduce_calls"]/row["decode_steps"],
                  "AllReduce/token,", row["logical_input_bytes"]/row["decode_steps"], "B/token")
        if rank_records[0]['token_ids'] != rank_records[1]['token_ids']:
            raise SystemExit(f"Rank output mismatch: round {round_id}, layers {layers}")
        ids=rank_records[0]['token_ids']
        first=next((i for i,(before,after) in enumerate(zip(baseline,ids)) if before != after),None)
        quality.append(dict(layers=layers,rank_outputs_equal=True,
                            baseline_tokens_equal=ids==baseline,first_difference_token=first))
    quality_path=root/f"round-{round_id:02d}/quality.json"
    quality_path.write_text(json.dumps(quality,indent=2)+"\n")
    if any(not item['baseline_tokens_equal'] for item in quality):
        (root/'QUALITY_FAILED').touch()
        raise SystemExit(f"QUALITY FAILED: see {quality_path}; run is not accepted")

PY
touch "$out/COMPLETE"
bash "$repo/tools/analyze_run.sh" experiment5 "$out"
touch "$out/ACCEPTED"
echo "Raw results: $out"
