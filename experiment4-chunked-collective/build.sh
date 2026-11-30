#!/usr/bin/env bash
set -eo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/results"
src=$(mktemp -d "$here/results/build-XXXXXXXX")
git clone "${MINDIE_SOURCE:-https://github.com/Ascend/MindIE-LLM.git}" "$src"
git -C "$src" checkout --detach 1c18b4b7b907b07025a79f9868c32a0f98c2a8a4
git -C "$src" apply "$here/mindie-3.1.0-attention-chunk2.patch"
cd "$src/examples/atb_models"
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
"$here/../tools/with_ascend_env.sh" bash scripts/build.sh master
test -f output/atb_models/lib/libatb_speed_torch.so
printf 'export BUILT_ATB_MODELS=%q\n' "$PWD/output/atb_models" | tee "$src/build.env"
if [[ -n "${BUILD_PATH_FILE:-}" ]]; then
    printf '%s\n' "$PWD/output/atb_models" > "$BUILD_PATH_FILE"
fi
