"""Build only AllReduce; sequentially test per-process transport settings."""
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)

def counters():
    begin = time.monotonic()
    text = subprocess.check_output(['npu-smi', 'info', '-t', 'hccs', '-i', '32', '-c', '0'], text=True)
    values = {k: int(v) for k, v in re.findall(r'hccs (tx bytes|rx bytes)\s*:\s*\[(\d+)', text)}
    return {'time': time.monotonic(), 'begin': begin, 'hccs': values,
            'eth0_tx': int(Path('/sys/class/net/eth0/statistics/tx_bytes').read_text()),
            'eth0_rx': int(Path('/sys/class/net/eth0/statistics/rx_bytes').read_text())}

def main():
    with (ROOT / 'results/.experiment.lock').open('a') as lock, tempfile.TemporaryDirectory(prefix='hccl-path-') as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ)
        for k in ('HCCL_INTRA_PCIE_ENABLE', 'HCCL_INTRA_ROCE_ENABLE', 'HCCL_INTER_HCCS_DISABLE', 'HCCL_ALGO'):
            env.pop(k, None)
        env.update(MPICH_ALLOW_RUN_AS_ROOT='1', MPICH_ALLOW_RUN_AS_ROOT_CONFIRM='1', HCCL_TEST_USE_DEVS='0,1', HCCL_BUFFSIZE='120', HCCL_CONNECT_TIMEOUT='120', HCCL_EXEC_TIMEOUT='120', ASCEND_GLOBAL_LOG_LEVEL='1')
        cann = Path('/usr/local/Ascend/cann-9.0.1')
        src = cann / 'tools/hccl_test'
        binary = Path(tmp) / 'all_reduce_test'
        command = ['g++', '-std=c++11', '-O2', *map(str, (src / 'common/src').glob('*.cc')),
                   str(src / 'opbase_test/hccl_allreduce_rootinfo_test.cc'),
                   '-I'+str(src / 'common/src'), '-I'+str(src / 'opbase_test'),
                   '-I'+str(cann / 'include'), '-I/usr/include/mpich-aarch64',
                   '-L'+str(cann / 'lib64'), '-L/usr/lib64/mpich/lib', '-lhccl', '-lacl_rt', '-lmpi', '-lmsprofiler', '-o', str(binary)]
        run(command)
        modes = {'default': {}, 'pcie_only': {'HCCL_INTRA_PCIE_ENABLE':'1', 'HCCL_INTRA_ROCE_ENABLE':'0'},
                 'roce_only': {'HCCL_INTRA_PCIE_ENABLE':'0', 'HCCL_INTRA_ROCE_ENABLE':'1'},
                 'inter_hccs_disabled': {'HCCL_INTER_HCCS_DISABLE':'true'}}
        results = []
        for name, flags in modes.items():
            before = counters()
            with (HERE / ('transport-'+name+'.log')).open('w') as log:
                proc = subprocess.Popen(['/usr/lib64/mpich/bin/mpirun', '-n', '2', str(binary), '-b', '16M', '-e', '64M', '-f', '2', '-d', 'fp32', '-o', 'sum', '-p', '2', '-n', '100', '-w', '10', '-c', '1', '-z', '0'], env={**env, **flags}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                timed_out = False
                try:
                    rc = proc.wait(timeout=70)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGTERM)
                    try: rc = proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        rc = proc.wait()
            after = counters()
            output = (HERE / ('transport-'+name+'.log')).read_text()
            rows = re.findall(r'^(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\w+)', output, re.M)
            record = dict(mode=name, flags=flags, pid=proc.pid, exit_code=rc, timed_out=timed_out,
                          valid=rc == 0 and len(rows)==3 and all(r[3]=='success' for r in rows), results=rows,
                          before=before, after=after)
            results.append(record)
            (HERE / 'transport_results.json').write_text(json.dumps(results, indent=2)+'\n')
            print(json.dumps(record), flush=True)

if __name__ == '__main__':
    main()
