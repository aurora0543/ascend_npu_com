#!/usr/bin/env bash
# Repeatable MindIE prefix-cache A/B for the local 2-NPU Qwen2.5-7B setup.
set -Eeuo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
EXP_DIR="$ROOT_DIR/experiments/experiment1-prefix-cache"
MODEL_NAME_HINT="Qwen2.5-7B-Instruct"
MODEL_DIR="${MODEL_DIR:-}"
SERVICE_ROOT="${MINDIE_SERVICE_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-service}"
SERVICE_BIN="$SERVICE_ROOT/bin/mindieservice_daemon"
N_REQUESTS="${N_REQUESTS:-10}"
ROUNDS="${PREFIX_CACHE_ROUNDS:-1}"
PREFIX_WORDS="${PREFIX_WORDS:-256}"
MAX_TOKENS="${MAX_TOKENS:-16}"
PORT="${PORT:-1025}"
MODEL_NAME="${MODEL_NAME:-qwen25_7b}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
PROFILE="${PROFILE:-1}"
SHUTDOWN_TIMEOUT="${SHUTDOWN_TIMEOUT:-60}"
MSPROF_SHUTDOWN_TIMEOUT="${MSPROF_SHUTDOWN_TIMEOUT:-600}"
export MSPROF_RUNTIME_API="${MSPROF_RUNTIME_API:-off}"
MSPROF_BIN="${MSPROF_BIN:-$(command -v msprof || true)}"
MODEL_DIR_ENV="$MODEL_DIR"

# Resolve the checkpoint directory. MODEL_DIR wins when it points at a real
# directory; otherwise fall back to the known locations so a stale value left
# in the shell (for example MODEL_DIR=/models/... copied from another
# container) does not abort the run.
model_candidates() {
    local hint
    for hint in "$MODEL_NAME_HINT" "$MODEL_NAME_HINT-FP16"; do
        printf '%s\n' "$ROOT_DIR/models/$hint" "/models/$hint" "$HOME/models/$hint"
    done
}

resolve_model_dir() {
    local candidate
    if [[ -n "$MODEL_DIR_ENV" ]]; then
        if [[ -d "$MODEL_DIR_ENV" ]]; then
            printf '%s\n' "$MODEL_DIR_ENV"
            return 0
        fi
        echo "Ignoring MODEL_DIR=$MODEL_DIR_ENV (not a directory); searching known locations." >&2
    fi
    while IFS= read -r candidate; do
        if [[ -d "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done < <(model_candidates)
    return 1
}

if ! MODEL_DIR=$(resolve_model_dir); then
    {
        echo "Model directory missing. Looked for:"
        if [[ -n "$MODEL_DIR_ENV" ]]; then
            echo "  $MODEL_DIR_ENV (from MODEL_DIR; not a directory)"
        fi
        while IFS= read -r candidate; do
            echo "  $candidate"
        done < <(model_candidates)
        echo "Download the checkpoint or set MODEL_DIR to an existing Qwen2.5-7B-Instruct directory."
    } >&2
    exit 2
fi
if [[ ! -f "$MODEL_DIR/config.json" || ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
    echo "Model directory $MODEL_DIR is incomplete: expected config.json and model.safetensors.index.json; download the full checkpoint." >&2
    exit 2
fi

RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RESULT_DIR="$ROOT_DIR/results/experiment1-prefix-cache-$RUN_ID"
mkdir -p "$ROOT_DIR/results"
mkdir "$RESULT_DIR"
chmod 750 "$RESULT_DIR"
if [[ "${CLEANUP_STALE_MINDIE_SHM:-0}" == "1" ]]; then
    python3 "$ROOT_DIR/tools/cleanup_stale_mindie_shm.py"
fi
BASE_CONFIG="$RESULT_DIR/baseline.json"
PREFIX_CONFIG="$RESULT_DIR/prefix_cache.json"
cp "$EXP_DIR/configs/baseline.json" "$BASE_CONFIG"
SERVICE_PID=""
SERVICE_APP_PID=""
ACTIVE_CONFIG=""
ACTIVE_RUN_TAG=""
list_new_backend_pids() {
    python3 - "$ACTIVE_RUN_TAG" <<'PY_BACK'
from pathlib import Path
import sys
tag = b"MINDIE_EXPERIMENT_RUN=" + sys.argv[1].encode()
for proc in Path("/proc").glob("[0-9]*"):
    try:
        if (proc / "comm").read_text().strip() == "mindie_llm_back" and tag in (proc / "environ").read_bytes().split(b"\0"):
            stat = (proc / "stat").read_text()
            if stat[stat.rfind(")") + 2] == "Z":
                continue
            print(proc.name)
    except (OSError, UnicodeError):
        continue
PY_BACK
}

process_running() {
    local pid="$1" state
    kill -0 "$pid" 2>/dev/null || return 1
    state=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)
    [[ "$state" != "Z" && -n "$state" ]]
}

find_service_app_pid() {
    [[ -n "$ACTIVE_CONFIG" ]] || return 1
    python3 - "$SERVICE_BIN" "$ACTIVE_CONFIG" <<'PY'
import pathlib, sys
binary, config = (s.encode() for s in sys.argv[1:])
matches = {}
for proc in pathlib.Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        cmd = (proc / "cmdline").read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    argv = cmd.split(b"\0")
    if argv[0] != binary or config not in argv:
        continue
    try:
        ppid = int((proc / "stat").read_text().split()[3])
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    matches[int(proc.name)] = ppid
roots = sorted(pid for pid, ppid in matches.items() if ppid not in matches)
if roots:
    print(roots[0])
    raise SystemExit(0)
raise SystemExit(1)
PY
}

cleanup_service() {
    if [[ -n "$SERVICE_PID" ]]; then
        local backend_pid
        local app_pid="${SERVICE_APP_PID:-}"
        local deadline
        if [[ -z "$app_pid" ]]; then
            app_pid=$(find_service_app_pid || true)
        fi
        if [[ -n "$app_pid" ]]; then
            echo "Stopping MindIE service pid=$app_pid"
            kill -TERM "$app_pid" 2>/dev/null || true
        elif kill -0 "$SERVICE_PID" 2>/dev/null; then
            echo "MindIE process was not found; stopping service launcher pid=$SERVICE_PID"
            kill -TERM "$SERVICE_PID" 2>/dev/null || true
        fi
        # Let the daemon handle its backends. Signalling them at the same time
        # as the daemon interrupts shared-memory receives and produces noisy
        # Invalid message length errors during an otherwise normal shutdown.
        deadline=$((SECONDS + SHUTDOWN_TIMEOUT))
        while (( SECONDS < deadline )); do
            local app_alive=""
            local backend_alive=""
            app_alive=$(find_service_app_pid || true)
            backend_alive=$(list_new_backend_pids || true)
            if [[ -z "$app_alive" && -z "$backend_alive" ]]; then
                break
            fi
            sleep 1
        done
        app_pid=$(find_service_app_pid || true)
        if [[ -n "$app_pid" ]]; then
            echo "MindIE did not stop after SIGTERM; sending SIGKILL to pid=$app_pid" >&2
            kill -KILL "$app_pid" 2>/dev/null || true
        fi
        while IFS= read -r backend_pid; do
            [[ -n "$backend_pid" ]] || continue
            echo "MindIE backend remained after daemon shutdown; sending SIGKILL to pid=$backend_pid" >&2
            kill -KILL "$backend_pid" 2>/dev/null || true
        done < <(list_new_backend_pids)
        # msprof remains alive after MindIE exits while it exports collected
        # data. Give that independent phase its own, longer grace period.
        if process_running "$SERVICE_PID"; then
            echo "MindIE stopped; waiting up to ${MSPROF_SHUTDOWN_TIMEOUT}s for profiler export (pid=$SERVICE_PID)"
            deadline=$((SECONDS + MSPROF_SHUTDOWN_TIMEOUT))
            while process_running "$SERVICE_PID" && (( SECONDS < deadline )); do
                sleep 1
            done
        fi
        if process_running "$SERVICE_PID"; then
            echo "Profiler did not finish within ${MSPROF_SHUTDOWN_TIMEOUT}s; terminating launcher. Profile may be incomplete." >&2
            kill -TERM "$SERVICE_PID" 2>/dev/null || true
            sleep 2
            kill -KILL "$SERVICE_PID" 2>/dev/null || true
        fi
        wait "$SERVICE_PID" 2>/dev/null || true
    fi
    SERVICE_PID=""
    SERVICE_APP_PID=""
    ACTIVE_CONFIG=""

}
trap cleanup_service EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

[[ -x "$SERVICE_BIN" ]] || { echo "Missing $SERVICE_BIN" >&2; exit 2; }

# MindIE needs CANN, ATB, MindIE and Torch shared libraries on the loader path.
# A bare `bash run_prefix_cache_ab.sh` does not have them, so load the
# repository environment script unless the daemon already resolves cleanly.
# Third-party env scripts are not `set -u` clean (e.g. ZSH_VERSION), hence the
# temporary nounset relaxation.
missing_libs() {
    ldd "$SERVICE_BIN" 2>/dev/null | grep -c 'not found' || true
}
if [[ "$(missing_libs)" -gt 0 && -f "$ROOT_DIR/tools/setup_env.sh" ]]; then
    echo "Loading runtime environment from $ROOT_DIR/tools/setup_env.sh"
    set +u
    # shellcheck disable=SC1091
    source "$ROOT_DIR/tools/setup_env.sh"
    set -u
fi
if [[ "$(missing_libs)" -gt 0 ]]; then
    echo "MindIE daemon still cannot resolve its shared libraries:" >&2
    ldd "$SERVICE_BIN" 2>/dev/null | grep 'not found' >&2 || true
    echo "Load the container environment first: source $ROOT_DIR/tools/setup_env.sh" >&2
    exit 2
fi
MSPROF_BIN="${MSPROF_BIN:-$(command -v msprof || true)}"

if [[ "$PROFILE" == "1" && -z "$MSPROF_BIN" ]]; then
    echo "PROFILE=1 but msprof was not found; source the CANN environment or set MSPROF_BIN." >&2
    exit 2
fi
command -v timeout >/dev/null || { echo "GNU timeout is required" >&2; exit 2; }
[[ -d "$MODEL_DIR" ]] || { echo "Model directory missing: $MODEL_DIR" >&2; exit 2; }

# Verify actual checkpoint dtype before setting model metadata. Never relabel BF16 weights as FP16.
python3 - "$MODEL_DIR" <<'PY'
import json, sys
from pathlib import Path
from safetensors import safe_open

p = Path(sys.argv[1])
index = json.loads((p / "model.safetensors.index.json").read_text())
expected = len(index["weight_map"])
seen, wrong = 0, []
for shard in sorted(p.glob("*.safetensors")):
    with safe_open(shard, framework="pt", device="cpu") as f:
        for name in f.keys():
            seen += 1
            dtype = f.get_slice(name).get_dtype()
            if dtype != "F16":
                wrong.append((shard.name, name, str(dtype)))
if seen != expected or wrong:
    raise SystemExit(f"Checkpoint is not fully FP16: tensors={seen}/{expected}; first mismatches={wrong[:5]}")
cfg_path = p / "config.json"
cfg = json.loads(cfg_path.read_text())
if cfg.get("torch_dtype") != "float16":
    raise SystemExit(f"FP16 model must declare torch_dtype=float16 in {cfg_path}")
print(f"Verified {seen} FP16 tensors and checkpoint metadata")
PY

export MINDIE_LOG_TO_STDOUT=1
export MINDIE_LOG_LEVEL=INFO
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export NPU_MEMORY_FRACTION="${NPU_MEMORY_FRACTION:-0.92}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-120}"
export ATB_LLM_ENABLE_AUTO_TRANSPOSE="${ATB_LLM_ENABLE_AUTO_TRANSPOSE:-0}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}"
# CANN 9.0.1 rejects HCCL_EXEC_TIMEOUT=0 as invalid. Preserve the vendor default
# (unset) unless the caller explicitly supplies a valid timeout.
if [[ -n "${HCCL_EXEC_TIMEOUT:-}" ]]; then
    export HCCL_EXEC_TIMEOUT
else
    unset HCCL_EXEC_TIMEOUT
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
bash "$ROOT_DIR/tools/record_run_metadata.sh" "$RESULT_DIR" experiment1
printf 'MSPROF_RUNTIME_API=%s\n' "$MSPROF_RUNTIME_API" >> "$RESULT_DIR/run_metadata.txt"
printf 'resolved_parameters=MODEL_DIR=%s N_REQUESTS=%s PREFIX_WORDS=%s MAX_TOKENS=%s PORT=%s PROFILE=%s STARTUP_TIMEOUT=%s\n' \
    "$MODEL_DIR" "$N_REQUESTS" "$PREFIX_WORDS" "$MAX_TOKENS" "$PORT" "$PROFILE" "$STARTUP_TIMEOUT" \
    >> "$RESULT_DIR/run_metadata.txt"

# Create matched service configs; only plugin_params differs between the two arms.
python3 - "$BASE_CONFIG" "$PREFIX_CONFIG" "$MODEL_DIR" "$MODEL_NAME" "$PORT" <<'PY'
import json, sys
from pathlib import Path

base_path, prefix_path, model_dir, model_name, port = sys.argv[1:]
base = json.loads(Path(base_path).read_text())
prefix = json.loads(json.dumps(base))
for cfg, enabled in ((base, False), (prefix, True)):
    cfg["ServerConfig"]["port"] = int(port)
    cfg["ServerConfig"]["managementPort"] = int(port) + 1
    cfg["ServerConfig"]["metricsPort"] = int(port) + 2
    cfg["ServerConfig"]["httpsEnabled"] = False
    cfg["BackendConfig"]["npuDeviceIds"] = [[0, 1]]
    model = cfg["BackendConfig"]["ModelDeployConfig"]["ModelConfig"][0]
    model["modelName"] = model_name
    model["modelWeightPath"] = str(Path(model_dir).resolve())
    model["worldSize"] = 2
    model["backendType"] = "atb"
    model["trustRemoteCode"] = False
    if enabled:
        model["plugin_params"] = json.dumps({"plugin_type": "prefix_cache"}, separators=(",", ":"))
    else:
        model.pop("plugin_params", None)
    cfg["BackendConfig"]["ScheduleConfig"].update({
        "maxPrefillBatchSize": 8, "maxPrefillTokens": 4096,
        "maxBatchSize": 8, "maxIterTimes": 128,
    })
for path, cfg in ((Path(base_path), base), (Path(prefix_path), prefix)):
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    path.chmod(0o640)
    print(f"Wrote {path} mode=640")
PY

python3 - "$PORT" <<'PY_PORT'
import socket, sys
for port in range(int(sys.argv[1]), int(sys.argv[1]) + 3):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
PY_PORT

wait_ready() {
    local label="$1" log_file="$2" deadline=$((SECONDS + STARTUP_TIMEOUT))
    while (( SECONDS < deadline )); do
        local app_now=""
        app_now=$(find_service_app_pid || true)
        if [[ -n "$app_now" ]]; then
            SERVICE_APP_PID="$app_now"
        fi
        if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
            echo "MindIE exited before becoming ready; last log lines:" >&2
            tail -80 "$log_file" >&2 || true
            return 1
        fi
        if python3 - "$PORT" <<'PY' >/dev/null 2>&1
import socket, sys
s=socket.socket(); s.settimeout(1)
try: s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError: raise SystemExit(1)
finally: s.close()
PY
        then
            # A listening socket alone does not prove that model initialization and
            # inference warm-up completed. Require one successful generated token.
            if timeout --foreground -k 2 "$((deadline - SECONDS > 0 ? deadline - SECONDS : 1))" python3 - "$ROOT_DIR/tools" "$PORT" "$MODEL_NAME" <<'PY' >/dev/null 2>&1
import sys
sys.path.insert(0, sys.argv[1])
from benchmark_openai import request_once
try:
    result = request_once(
        f"http://127.0.0.1:{sys.argv[2]}/v1/chat/completions",
        sys.argv[3], "Readiness probe only. Reply with one word.", 2, "", False,
    )
    if not result["stream_chunks"]:
        raise RuntimeError("readiness inference returned no generated chunks")
except Exception:
    raise SystemExit(1)
PY
            then
                echo "$label passed a real inference readiness probe on port $PORT"
                return 0
            fi
        fi
        sleep 2
    done
    echo "Timed out waiting for MindIE; last log lines:" >&2
    tail -80 "$log_file" >&2 || true
    return 1
}

run_arm() {
    local label="$1" config="$2"
    local log_file="$RESULT_DIR/${label}_service.log"
    local csv_file="$RESULT_DIR/${label}.csv"
    local profiler_dir="$RESULT_DIR/${label}_msprof"
    ACTIVE_RUN_TAG="$RESULT_DIR/$label"
    export MINDIE_EXPERIMENT_RUN="$ACTIVE_RUN_TAG"
    mkdir -p "$profiler_dir"
    echo "Starting $label with $config"
    ACTIVE_CONFIG="$config"
    if [[ "$PROFILE" == "1" ]]; then
        "$MSPROF_BIN" --output="$profiler_dir" --hccl=on --task-time=on --runtime-api="$MSPROF_RUNTIME_API" \
            "$SERVICE_BIN" --config-file "$config" >"$log_file" 2>&1 &
    else
        "$SERVICE_BIN" --config-file "$config" >"$log_file" 2>&1 &
    fi
    SERVICE_PID=$!
    wait_ready "$label" "$log_file"
    if command -v npu-smi >/dev/null; then
        timeout --foreground -k 2 10 npu-smi info >"$RESULT_DIR/${label}_ready_npu.txt" 2>&1 || true
    fi
    python3 "$EXP_DIR/benchmark_prefix.py" \
        --url "http://127.0.0.1:$PORT/v1/chat/completions" \
        --model "$MODEL_NAME" --requests "$N_REQUESTS" \
        --prefix-words "$PREFIX_WORDS" --max-tokens "$MAX_TOKENS" \
        --warmup --label "$label" --output "$csv_file"
    if command -v npu-smi >/dev/null; then
        timeout --foreground -k 2 10 npu-smi info >"$RESULT_DIR/${label}_after_npu.txt" 2>&1 || true
    fi
    echo "Prefix Cache Reporter lines for $label:"
    grep -n 'Prefix Cache Reporter' "$log_file" || echo "(no reporter lines found in service log)"
    cleanup_service
    if [[ "${CLEANUP_STALE_MINDIE_SHM:-0}" == "1" ]]; then
        python3 "$ROOT_DIR/tools/cleanup_stale_mindie_shm.py"
    fi
    sleep 3
    if [[ "$PROFILE" == "1" ]]; then
        echo "msprof artifacts for $label:"
        find "$profiler_dir" -maxdepth 5 -type f -printf '%p (%s bytes)\n' >"$profiler_dir/artifact_manifest.txt"
        echo "Wrote artifact manifest: $profiler_dir/artifact_manifest.txt"
    fi
}

echo "Results directory: $RESULT_DIR"
echo "Repository: $ROOT_DIR"
echo "Model directory: $MODEL_DIR"
echo "Ascend SLOG diagnostics are enabled and captured in the service logs."
if [[ "$PROFILE" == "1" ]]; then
    echo "msprof HCCL/task-time profiling enabled (runtime API: $MSPROF_RUNTIME_API); profiled request latencies include profiler overhead."
else
    echo "msprof collection is disabled (PROFILE=0)."
fi
if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
    echo "ASCEND_RT_VISIBLE_DEVICES is set to '$ASCEND_RT_VISIBLE_DEVICES'; MindIE config selects NPU IDs 0,1."
else
    echo "ASCEND_RT_VISIBLE_DEVICES is unset; MindIE config selects NPU IDs 0,1 using the container's default device mapping."
fi
if [[ ! "$ROUNDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "PREFIX_CACHE_ROUNDS must be a positive integer" >&2
    exit 2
fi
printf 'resolved_parameters=ROUNDS=%s ABBA=true\n' "$ROUNDS" >> "$RESULT_DIR/run_metadata.txt"
for ((round=1; round<=ROUNDS; round++)); do
    printf -v suffix '%02d' "$round"
    run_arm "baseline_r${suffix}_a" "$BASE_CONFIG"
    run_arm "prefix_cache_r${suffix}_b" "$PREFIX_CONFIG"
    run_arm "prefix_cache_r${suffix}_c" "$PREFIX_CONFIG"
    run_arm "baseline_r${suffix}_d" "$BASE_CONFIG"
done

python3 - "$RESULT_DIR" "$ROUNDS" <<'PY'
import csv, statistics, sys
from pathlib import Path
p=Path(sys.argv[1]); rounds=int(sys.argv[2])
for label in ("baseline", "prefix_cache"):
    rows=[]
    for path in sorted(p.glob(f"{label}_r*_*.csv")):
        rows.extend(csv.DictReader(path.open()))
    print(f"\n{label}: {len(rows)} measured requests across {rounds * 2} service runs")
    for col in ("ttft_ms", "tpot_ms", "elapsed_ms"):
        xs=[float(r[col]) for r in rows if r[col]]
        if not xs:
            print(f"  {col}: unavailable")
            continue
        print(f"  {col} median={statistics.median(xs):.3f} ms mean={statistics.mean(xs):.3f} ms")
PY
echo "Finished. Compare the CSV files and inspect the service logs under $RESULT_DIR."
if [[ "$PROFILE" == 1 ]]; then
    touch "$RESULT_DIR/COMPLETE"
    bash "$ROOT_DIR/tools/analyze_run.sh" experiment1 "$RESULT_DIR"
fi
