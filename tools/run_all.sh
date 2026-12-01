#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$repo"
usage() {
    echo "Usage: bash tools/run_all.sh [--only ID[,ID...]] (IDs: 1,2,3,4,5,flashcomm)"
    echo "Example: bash tools/run_all.sh --only 1,2,3,5"
}
selected="1,2,3,4,5,flashcomm"
while (($#)); do
    case "$1" in
        --only) (($# >= 2)) || { usage >&2; exit 2; }; selected=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done
selected=${selected//experiment/}
IFS=, read -r -a requested <<< "$selected"
declare -A run_selected=()
for id in "${requested[@]}"; do
    id=${id//[[:space:]]/}
    case "$id" in
        1|2|3|4|5) key="experiment$id" ;;
        flashcomm) key=flashcomm ;;
        *) echo "Unsupported experiment ID: $id" >&2; exit 2 ;;
    esac
    [[ -z "${run_selected[$key]:-}" ]] || { echo "Duplicate experiment ID: $id" >&2; exit 2; }
    run_selected[$key]=1
done
(( ${#run_selected[@]} > 0 )) || { echo "Select at least one experiment" >&2; exit 2; }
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
if [[ -n "${run_selected[experiment1]:-}" || -n "${run_selected[experiment4]:-}" ]]; then bash tools/check_ascend.sh; fi
if [[ -n "${run_selected[experiment1]:-}" ]]; then command -v msprof >/dev/null || { echo "Missing msprof" >&2; exit 2; }; fi
if [[ -n "${run_selected[experiment5]:-}" ]]; then python3 -c 'import accelerate, matplotlib, safetensors, transformers; assert transformers.__version__ == "4.46.3", transformers.__version__'; fi
mkdir -p results
suite=$(mktemp -d "$repo/results/suite-XXXXXXXX")
echo "Suite results: $suite"
trap 'echo "Failed at line $LINENO. Logs: $suite" >&2' ERR

collect() {
    local id=$1 analysis
    shift
    EXPERIMENT_RESULT_FILE="$suite/$id.source" bash "$@" 2>&1 | tee "$suite/$id.log"
    IFS= read -r analysis < "$suite/$id.source"
    if [[ ! -f "$analysis/COMPLETE" || ! -f "$analysis/$id-comparison.csv" || ! -s "$analysis/metrics.csv" ]]; then
        echo "$id: missing completed analysis in $analysis" >&2
        return 1
    fi
    python3 tools/validate_cost_metrics.py "$id" "$analysis/metrics.csv"
    cp -R "$analysis" "$suite/$id"
}
if [[ -n "${run_selected[experiment1]:-}" ]]; then collect experiment1 experiments/experiment1-prefix-cache/run_prefix_cache_ab.sh; fi
if [[ -n "${run_selected[experiment2]:-}" ]]; then collect experiment2 experiments/experiment2-collective-fusion/run_qwen_batch_ab.sh; fi
if [[ -n "${run_selected[experiment3]:-}" ]]; then collect experiment3 experiments/experiment3-dap-dual-microbatch/run_ab.sh; fi
if [[ -n "${run_selected[experiment4]:-}" && -z "${BUILT_ATB_MODELS:-}" ]]; then
    BUILD_PATH_FILE="$suite/build.log.path" bash experiments/experiment4-chunked-collective/build.sh | tee "$suite/build.log"
    BUILT_ATB_MODELS=$(tail -1 "$suite/build.log.path")
    export BUILT_ATB_MODELS
fi
if [[ -n "${run_selected[experiment4]:-}" ]]; then collect experiment4 experiments/experiment4-chunked-collective/run_model_chunk_ab.sh; fi
if [[ -n "${run_selected[experiment5]:-}" ]]; then collect experiment5 experiments/experiment5-local-mlp-recomputation/run_ab.sh --tokens 160; fi
if [[ -n "${run_selected[flashcomm]:-}" ]]; then collect flashcomm experiments/flashcomm/run_ab.sh; fi
python3 tools/compare_suite.py "$suite" --only "$(IFS=,; echo "${!run_selected[*]}")"
touch "$suite/COMPLETE"
echo "All experiments completed. CSV, PNG and logs: $suite"
