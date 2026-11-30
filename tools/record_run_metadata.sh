#!/usr/bin/env bash
# Save a small environment manifest beside raw experiment output.
set -uo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: bash tools/record_run_metadata.sh <result-directory> <experiment-id>" >&2
    exit 2
fi

result_dir="$1"
experiment="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$result_dir"
{
    printf 'experiment=%s\n' "$experiment"
    printf 'captured_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'repository=%s\n' "$root"
    printf 'repository_commit='
    git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown
    printf 'repository_dirty_paths:\n'
    git -C "$root" status --short 2>/dev/null || true
    printf 'host='; uname -a
    printf 'python='; python3 --version 2>&1
    printf 'selected_environment:\n'
    for key in MODEL_DIR ASCEND_RT_VISIBLE_DEVICES ATB_ROOT BIND_CPU RESERVED_MEMORY_GB \
        BATCH_CONTROL_ROUNDS MAX_OUTPUT_LENGTH ATB_PROFILING_ENABLE PROFILING_LEVEL \
        PROFILE PORT N_REQUESTS PREFIX_WORDS MAX_TOKENS STARTUP_TIMEOUT HCCL_BUFFSIZE \
        NPU_MEMORY_FRACTION OMP_NUM_THREADS; do
        if [[ -n "${!key:-}" ]]; then printf '%s=%s\n' "$key" "${!key}"; fi
    done
    printf 'python_packages:\n'
    python3 -m pip show torch torch-npu transformers accelerate safetensors 2>/dev/null \
        | awk '/^(Name|Version):/' || true
    printf 'msprof_path='
    command -v msprof 2>/dev/null || echo unavailable
    if [[ -n "${ATB_ROOT:-}" ]]; then
        printf 'atb_root=%s\n' "$ATB_ROOT"
        printf 'atb_git_commit='
        git -C "$ATB_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable
    fi
    printf 'npu_smi_info:\n'
    if command -v timeout >/dev/null && command -v npu-smi >/dev/null; then
        timeout --foreground -k 2 10 npu-smi info 2>&1 || echo "npu-smi probe failed or timed out"
    else
        echo "npu-smi or timeout unavailable"
    fi
} > "$result_dir/run_metadata.txt"
