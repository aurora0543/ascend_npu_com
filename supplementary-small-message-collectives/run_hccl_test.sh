#!/usr/bin/env bash
# Build the CANN-provided HCCL test in a temporary directory and run a two-rank AllReduce scan.
set -Eeuo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${ASCEND_GUARDED_SCRIPT:-}" != "$script_dir/$(basename "${BASH_SOURCE[0]}")" ]]; then
    exec python3 "$script_dir/../tools/guard_run.py" "$script_dir/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
unset ASCEND_GUARDED_SCRIPT

CANN_ROOT=${CANN_ROOT:-/usr/local/Ascend/cann-9.0.1}
MPI_INCLUDE=${MPI_INCLUDE:-/usr/include/mpich-aarch64}
MPI_LIB=${MPI_LIB:-/usr/lib64/mpich/lib}
MPI_BIN=${MPI_BIN:-/usr/lib64/mpich/bin}
TEST_SOURCE="$CANN_ROOT/tools/hccl_test"
TEST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hccl_test.XXXXXX")
trap 'rm -rf "$TEST_DIR"' EXIT

if [[ ! -d "$TEST_SOURCE" || ! -d "$MPI_INCLUDE" || ! -d "$MPI_LIB" ]]; then
    echo "Missing CANN hccl_test or MPICH development files" >&2
    exit 2
fi
set +u
source "$CANN_ROOT/set_env.sh"
set -u
cp -a "$TEST_SOURCE" "$TEST_DIR/source"
mkdir -p "$TEST_DIR/source/local_mpi"
ln -s "$MPI_INCLUDE" "$TEST_DIR/source/local_mpi/include"
ln -s "$MPI_LIB" "$TEST_DIR/source/local_mpi/lib"
make -C "$TEST_DIR/source" MPI_HOME="$TEST_DIR/source/local_mpi" ASCEND_DIR="$CANN_ROOT"

export PATH="$MPI_BIN:$PATH"
export LD_LIBRARY_PATH="$CANN_ROOT/lib64:$MPI_LIB:${LD_LIBRARY_PATH:-}"
export HCCL_TEST_USE_DEVS=${HCCL_TEST_USE_DEVS:-0,1}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-120}
mpirun -n 2 "$TEST_DIR/source/bin/all_reduce_test" \
    -b "${START_SIZE:-1K}" -e "${END_SIZE:-1M}" -f 2 -d fp32 -o sum -p 2 \
    -n "${ITERATIONS:-50}" -w "${WARMUP:-10}" -c 1 -z "${ZERO_COPY:-0}"
