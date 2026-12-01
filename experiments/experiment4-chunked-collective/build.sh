#!/usr/bin/env bash
set -eo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/results"
if [[ -n "${BUILD_SOURCE_DIR:-}" ]]; then
    src=$(cd "$BUILD_SOURCE_DIR" && pwd -P)
    test "$(env -u LD_LIBRARY_PATH git -C "$src" rev-parse HEAD)" = 1c18b4b7b907b07025a79f9868c32a0f98c2a8a4
    # A resumed tree must already contain exactly the applicable patch.
    env -u LD_LIBRARY_PATH git -C "$src" apply --reverse --check "$here/mindie-3.1.0-attention-chunk2.patch"
else
src=$(mktemp -d "$here/results/build-XXXXXXXX")
# Ascend setup adds libraries to LD_LIBRARY_PATH that can conflict with the
# system OpenSSL used by git-remote-https. Keep Git on the system libraries;
# the build below loads the Ascend environment separately.
env -u LD_LIBRARY_PATH git clone "${MINDIE_SOURCE:-https://github.com/Ascend/MindIE-LLM.git}" "$src"
env -u LD_LIBRARY_PATH git -C "$src" checkout --detach 1c18b4b7b907b07025a79f9868c32a0f98c2a8a4
env -u LD_LIBRARY_PATH git -C "$src" apply "$here/mindie-3.1.0-attention-chunk2.patch"
fi
# CMake also links system curl/LDAP. Prefer system libraries for CMake and
# make, including the absolute /usr/bin/cmake invoked by generated Makefiles.
export CHUNK2_REAL_CMAKE=$(command -v cmake)
export CHUNK2_REAL_MAKE=$(command -v make)
mkdir -p "$src/build-tools"
cat > "$src/build-tools/cmake" <<'SH'
#!/usr/bin/env bash
export LD_LIBRARY_PATH="/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$CHUNK2_REAL_CMAKE" "$@"
SH
cat > "$src/build-tools/make" <<'SH'
#!/usr/bin/env bash
export LD_LIBRARY_PATH="/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$CHUNK2_REAL_MAKE" "$@"
SH
chmod 755 "$src/build-tools/cmake" "$src/build-tools/make"
export PATH="$src/build-tools:$PATH"
cd "$src/examples/atb_models"
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
"$here/../../tools/with_ascend_env.sh" bash scripts/build.sh master
test -f output/atb_models/lib/libatb_speed_torch.so
printf 'export BUILT_ATB_MODELS=%q\n' "$PWD/output/atb_models" | tee "$src/build.env"
if [[ -n "${BUILD_PATH_FILE:-}" ]]; then
    printf '%s\n' "$PWD/output/atb_models" > "$BUILD_PATH_FILE"
fi
