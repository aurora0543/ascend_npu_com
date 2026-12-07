#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
EXP_DIR="$ROOT_DIR/experiments/ais-bench-network-bottleneck"
MODEL_DIR=${MODEL_DIR:-$ROOT_DIR/models/Qwen2.5-7B-Instruct}
PORT=${AIS_BENCH_PORT:-1025}
CONCURRENCY=${AIS_BENCH_CONCURRENCY:-34}
OUTPUT_TOKENS=${AIS_BENCH_OUTPUT_TOKENS:-128}
SERVICE_ROOT=${MINDIE_SERVICE_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-service}
SERVICE_BIN="$SERVICE_ROOT/bin/mindieservice_daemon"
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RESULT_DIR=${AIS_BENCH_WORK_DIR:-$ROOT_DIR/results/ais-bench-network-bottleneck-$RUN_ID}
SERVICE_PID=""
HCCL_BUFFSIZE_VALUE=${AIS_BENCH_HCCL_BUFFSIZE:-120}

[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/tokenizer.json" ]] || { echo "Incomplete MODEL_DIR: $MODEL_DIR" >&2; exit 2; }
[[ -x "$SERVICE_BIN" ]] || { echo "Missing MindIE daemon: $SERVICE_BIN" >&2; exit 2; }
command -v ais_bench >/dev/null || { echo "ais_bench is not on PATH" >&2; exit 2; }
mkdir -p "$RESULT_DIR"
RESULT_DIR=$(cd "$RESULT_DIR" && pwd -P)
export MODEL_DIR AIS_BENCH_DATA="$RESULT_DIR/prompts.jsonl" AIS_BENCH_PORT="$PORT"
export AIS_BENCH_CONCURRENCY="$CONCURRENCY" AIS_BENCH_OUTPUT_TOKENS="$OUTPUT_TOKENS"
export MINDIE_EXPERIMENT_RUN="$RESULT_DIR/mindie"

python3 - "$EXP_DIR/ais_bench_34.py" "$RESULT_DIR/ais_bench_34.py" "$MODEL_DIR" "$RESULT_DIR/prompts.jsonl" "$PORT" "$CONCURRENCY" "$OUTPUT_TOKENS" <<'PY_CFG'
import json, sys
from pathlib import Path
source, output, model, data, port, concurrency, tokens = sys.argv[1:]
text = Path(source).read_text()
for marker, value in (("\"__MODEL_DIR__\"", json.dumps(str(Path(model).resolve()))),
                      ("\"__DATA_PATH__\"", json.dumps(str(Path(data).resolve()))),
                      ("__PORT__", port), ("__CONCURRENCY__", concurrency),
                      ("__OUTPUT_TOKENS__", tokens)):
    text = text.replace(marker, value)
Path(output).write_text(text)
PY_CFG

python3 - "$EXP_DIR" "$RESULT_DIR" "$MODEL_DIR" "$PORT" "$CONCURRENCY" <<'PY'
import json, sys
from pathlib import Path

exp, result, model_dir, port, concurrency = sys.argv[1:]
result = Path(result)
config = json.loads((Path(exp).parent / "experiment1-prefix-cache/configs/baseline.json").read_text())
config["ServerConfig"].update(port=int(port), managementPort=int(port)+1, metricsPort=int(port)+2, httpsEnabled=False)
config["BackendConfig"]["npuDeviceIds"] = [[0, 1]]
config["BackendConfig"]["ModelDeployConfig"]["ModelConfig"][0].update(
    modelName="qwen25_7b", modelWeightPath=str(Path(model_dir).resolve()), worldSize=2,
    backendType="atb", trustRemoteCode=False,
)
config["BackendConfig"]["ScheduleConfig"].update(maxBatchSize=max(8, int(concurrency)))
(result / "mindie.json").write_text(json.dumps(config, indent=2) + "\n")
(result / "mindie.json").chmod(0o640)

# Same 128-token input length in all simultaneous model requests; "network" is
# one tokenizer token for the Qwen checkpoint used in this repository.
prompt = " ".join(["network"] * 128)
with (result / "prompts.jsonl").open("w", encoding="utf-8") as out:
    for i in range(max(34, int(concurrency))):
        out.write(json.dumps({"question": f"Request {i+1}: {prompt}. Reply concisely."}, ensure_ascii=False) + "\n")
PY

set +u
source "$ROOT_DIR/tools/setup_env.sh"
set -u
export HCCL_BUFFSIZE="$HCCL_BUFFSIZE_VALUE"
if [[ "${PROFILE:-0}" != "1" ]]; then unset ATB_PROFILING_ENABLE; fi
echo "Results: $RESULT_DIR"
echo "Starting MindIE TP=2 service on NPU 0,1; AIS-Bench concurrency=$CONCURRENCY, output cap=$OUTPUT_TOKENS, HCCL_BUFFSIZE=$HCCL_BUFFSIZE MiB"
{
    date -u +"captured_utc=%Y-%m-%dT%H:%M:%SZ"
    uname -a
    npu-smi info 2>&1 || true
    ip -br link 2>&1 || true
    tc qdisc show 2>&1 || true
} >"$RESULT_DIR/platform.txt"
"$SERVICE_BIN" --config-file "$RESULT_DIR/mindie.json" >"$RESULT_DIR/mindie.log" 2>&1 &
SERVICE_PID=$!
cleanup() {
    if [[ -n "$SERVICE_PID" ]] && kill -0 "$SERVICE_PID" 2>/dev/null; then
        kill -TERM "$SERVICE_PID" 2>/dev/null || true
        for _ in $(seq 1 90); do
            kill -0 "$SERVICE_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$SERVICE_PID" 2>/dev/null || true
        wait "$SERVICE_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

deadline=$((SECONDS + ${STARTUP_TIMEOUT:-900}))
ready=0
while (( SECONDS < deadline )); do
    if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
        echo "MindIE exited before readiness; last log lines:" >&2
        tail -80 "$RESULT_DIR/mindie.log" >&2 || true
        exit 1
    fi
    if python3 - "$PORT" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models", timeout=2) as response:
    json.load(response)
PY
    then
        ready=1
        break
    fi
    sleep 2
done
if [[ "$ready" != 1 ]]; then
    echo "Timed out waiting for MindIE; last log lines:" >&2
    tail -80 "$RESULT_DIR/mindie.log" >&2 || true
    exit 1
fi

echo "MindIE API is ready; running AIS-Bench perf mode with $CONCURRENCY concurrent requests."
echo "This run measures only AIS-Bench request metrics; HCCL_BUFFSIZE is the requested real-communication treatment."
ais_bench "$RESULT_DIR/ais_bench_34.py" --mode perf --num-prompts "$CONCURRENCY" \
    --max-num-workers 1 --work-dir "$RESULT_DIR/ais_bench"
echo "AIS-Bench results: $RESULT_DIR/ais_bench"
