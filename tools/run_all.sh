#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$repo"
source tools/setup_env.sh
set -u
if [[ -z "${MODEL_DIR:-}" ]]; then
    MODEL_DIR="$repo/supplementary-parallel-strategy/model-fp16"
    if [[ ! -d "$MODEL_DIR" ]]; then
        MODEL_DIR="$repo/models/Qwen2.5-7B-Instruct"
        if [[ -f "$MODEL_DIR/config.json" ]] && python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["torch_dtype"] != "bfloat16")' "$MODEL_DIR/config.json"; then
            python3 supplementary-parallel-strategy/prepare_fp16.py
            MODEL_DIR="$repo/supplementary-parallel-strategy/model-fp16"
        fi
    fi
fi
export MODEL_DIR ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
export PROFILE=1 ATB_PROFILING_ENABLE=1
bash tools/check_ascend.sh
command -v msprof >/dev/null || { echo "Missing msprof" >&2; exit 2; }
python3 -c 'import accelerate, matplotlib, safetensors, transformers; assert transformers.__version__ == "4.46.3", transformers.__version__'
mkdir -p results
suite=$(mktemp -d "$repo/results/suite-XXXXXXXX")
echo "Suite results: $suite"
trap 'echo "Failed at line $LINENO. Logs: $suite" >&2' ERR

collect() {
    local id=$1 log run
    shift
    log="$suite/$id.log"
    bash "$@" 2>&1 | tee "$log"
    run=$(sed -nE 's/^(Results directory|Raw results|Results): (.*)$/\2/p' "$log" | tail -1)
    [[ -f "$run/COMPLETE" ]] || { echo "$id: missing COMPLETE at $run" >&2; return 1; }
    if [[ "$id" == experiment1 ]]; then
        bash tools/export_experiment1.sh "$run"
    fi
    python3 tools/plot.py "$id" --run "$run" --output-dir "$suite"
}
collect experiment1 experiments/experiment1-prefix-cache/run_prefix_cache_ab.sh
collect experiment2 experiments/experiment2-collective-fusion/run_qwen_batch_ab.sh
collect experiment3 experiment3-dap-dual-microbatch/run_ab.sh
if [[ -z "${BUILT_ATB_MODELS:-}" ]]; then
    BUILD_PATH_FILE="$suite/build.log.path" bash experiment4-chunked-collective/build.sh | tee "$suite/build.log"
    BUILT_ATB_MODELS=$(tail -1 "$suite/build.log.path")
    export BUILT_ATB_MODELS
fi
collect experiment4 experiment4-chunked-collective/run_model_chunk_ab.sh
collect experiment5 experiments/experiment5-local-mlp-recomputation/run_ab.sh --tokens 160
collect flashcomm experiments/flashcomm/run_ab.sh
touch "$suite/COMPLETE"
echo "All experiments completed. CSV, PNG and logs: $suite"
