#!/usr/bin/env bash
# Per-communicator QoS experiment only; no device-global writes or competing jobs.
set -Eeuo pipefail
out=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
exec 9>"$out/../../../results/.experiment.lock"
flock -n 9 || { echo 'Another experiment is running' >&2; exit 75; }
source /usr/local/Ascend/cann-9.0.1/set_env.sh
build=$(mktemp -d /tmp/hccl-qos.XXXXXX)
trap 'rm -rf "$build"' EXIT
cp -a /usr/local/Ascend/cann-9.0.1/tools/hccl_test/. "$build/"
python3 - "$build/common/src/hccl_test_common.cc" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1]); s=p.read_text()
old='HCCLCHECK(HcclCommInitRootInfo(rank_size, &comm_id, rank_id, &hccl_comm));'
new='''HcclCommConfig config = {0};
        HcclCommConfigInit(&config);
        const char *qos = getenv("TEST_COMM_QOS");
        if (qos != nullptr) config.hcclQos = static_cast<uint32_t>(strtoul(qos, nullptr, 10));
        printf("rank=%u test_comm_qos=%u\\n", rank_id, config.hcclQos);
        HCCLCHECK(HcclCommInitRootInfoConfig(rank_size, &comm_id, rank_id, &config, &hccl_comm));'''
assert old in s
p.write_text(s.replace(old,new))
PY
diff -u /usr/local/Ascend/cann-9.0.1/tools/hccl_test/common/src/hccl_test_common.cc \
 "$build/common/src/hccl_test_common.cc" >"$out/hccl_test_qos.patch" || [[ $? == 1 ]]
g++ -std=c++11 -O2 "$build"/common/src/*.cc "$build/opbase_test/hccl_allreduce_rootinfo_test.cc" \
 -I"$build/common/src" -I"$build/opbase_test" -I/usr/local/Ascend/cann-9.0.1/include -I/usr/include/mpich-aarch64 \
 -L/usr/local/Ascend/cann-9.0.1/lib64 -L/usr/lib64/mpich/lib -lhccl -lacl_rt -lmpi -lmsprofiler -o "$build/all_reduce_test"
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.0.1/lib64:/usr/lib64/mpich/lib:${LD_LIBRARY_PATH:-}"
export HCCL_TEST_USE_DEVS=0,1 HCCL_BUFFSIZE=120 ASCEND_GLOBAL_LOG_LEVEL=1
unset HCCL_ALGO
for qos in default 0 7; do
 if [[ $qos == default ]]; then unset TEST_COMM_QOS; else export TEST_COMM_QOS=$qos; fi
 for trial in 1 2 3; do
  timeout -k 10 60 /usr/lib64/mpich/bin/mpirun -n 2 "$build/all_reduce_test" \
    -b 16M -e 64M -f 2 -d fp32 -o sum -p 2 -n 100 -w 10 -c 1 -z 0 >"$out/qos-$qos-$trial.log" 2>&1
  echo "QoS=$qos trial=$trial"
  tail -n 4 "$out/qos-$qos-$trial.log"
  [[ $(rg -c '^[0-9]+ +\|.*\| success$' "$out/qos-$qos-$trial.log") == 3 ]] || exit 1
 done
done
