#!/usr/bin/env python3
"""Run a real, bounded MindIE capacity trial with an exact free-HBM reservation."""
import argparse
import json
import re
import shutil
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent


def stop_group(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    # The daemon can exit before rank/helper processes in its group have exited.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--result', required=True)
    p.add_argument('--devices', default='0')
    p.add_argument('--available-gib', type=float, default=24)
    p.add_argument('--kv-gib', type=int, default=1)
    p.add_argument('--cpu-kv-gib', type=int, default=0)
    p.add_argument('--preempt', type=int, default=0)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--prefill-tokens', type=int, default=512)
    p.add_argument('--input-cap', type=int, default=384)
    p.add_argument('--seq-cap', type=int, default=512)
    p.add_argument('--output-tokens', type=int, default=64)
    p.add_argument('--prefix-cache', action='store_true')
    p.add_argument('--port', type=int, default=1025)
    p.add_argument('--startup-timeout', type=int, default=360)
    p.add_argument('--client-args', nargs=argparse.REMAINDER)
    a = p.parse_args()
    result = Path(a.result).resolve(); result.mkdir(parents=True, exist_ok=True)
    if (result/'status.json').exists():
        raise RuntimeError(f'Refusing to overwrite existing trial: {result}')
    (result/'arguments.json').write_text(json.dumps(vars(a), indent=2)+'\n')
    keys=['HCCL_BUFFSIZE','NPU_MEMORY_FRACTION','PYTORCH_NPU_ALLOC_CONF','ASCEND_SLOG_PRINT_TO_STDOUT','TE_PARALLEL_COMPILER']
    (result/'runtime_environment.json').write_text(json.dumps({k:os.environ.get(k) for k in keys},indent=2)+'\n')
    cfg = json.loads((ROOT/'experiments/experiment1-prefix-cache/configs/baseline.json').read_text())
    cfg['ServerConfig'].update(port=a.port, managementPort=a.port+1, metricsPort=a.port+2,
                               httpsEnabled=False, tokenTimeout=600, e2eTimeout=600)
    b = cfg['BackendConfig']; b['npuDeviceIds'] = [[int(d) for d in a.devices.split(',')]]
    d = b['ModelDeployConfig']; d.update(maxSeqLen=a.seq_cap, maxInputTokenLen=a.input_cap)
    m = d['ModelConfig'][0]
    m.update(modelName='memory14b', modelWeightPath=str(Path(a.model).resolve()),
             worldSize=len(b['npuDeviceIds'][0]), npuMemSize=a.kv_gib, cpuMemSize=a.cpu_kv_gib)
    m.pop('plugin_params', None)
    if a.prefix_cache:
        m['plugin_params'] = json.dumps({'plugin_type':'prefix_cache'})
    b['ScheduleConfig'].update(maxBatchSize=a.batch, maxPrefillBatchSize=min(2,a.batch),
                              maxPrefillTokens=a.prefill_tokens, maxIterTimes=a.output_tokens,
                              maxPreemptCount=a.preempt)
    path=result/'mindie.json'; path.write_text(json.dumps(cfg,indent=2)+'\n'); path.chmod(0o640)
    reserve = service = None
    status = {'status':'starting', 'started_unix':time.time()}
    def save():
        status['updated_unix']=time.time(); (result/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def snapshot():
        with (result/'npu_memory.log').open('a') as f:
            f.write(f'\nUTC_UNIX={time.time()}\n'); f.flush()
            subprocess.run(['npu-smi','info'],stdout=f,stderr=f,timeout=10)
        cgroup=Path('/sys/fs/cgroup/memory')
        values={n:(cgroup/n).read_text().strip() for n in ['memory.usage_in_bytes','memory.failcnt','memory.oom_control'] if (cgroup/n).exists()}
        with (result/'host_memory.jsonl').open('a') as f: f.write(json.dumps({'unix':time.time(),**values})+'\n')
    try:
        save(); snapshot()
        ready=result/'reservation_ready.json'
        if ready.exists(): ready.unlink()
        if a.available_gib > 0:
            log=(result/'reservation.log').open('w')
            reserve=subprocess.Popen([sys.executable,str(EXP/'reserve_npu_memory.py'),'--devices',a.devices,
                       '--available-gib',str(a.available_gib),'--ready-file',str(ready)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            until=time.monotonic()+90
            while not ready.exists():
                if reserve.poll() is not None: raise RuntimeError('Reservation process exited')
                if time.monotonic()>until: raise RuntimeError('Reservation startup timed out')
                time.sleep(1)
            records=json.loads(ready.read_text())
            for r in records:
                if abs(r['free_after_bytes']/1024**3-a.available_gib) > .125:
                    raise RuntimeError(f'Invalid HBM reservation: {records}')
            status['reservation']=records
        snapshot()
        env=os.environ.copy(); env.update(MINDIE_ASYNC_SCHEDULING_ENABLE='0',ATB_USE_TILING_COPY_STREAM='0')
        log=(result/'mindie.log').open('w')
        service=subprocess.Popen(['/usr/local/Ascend/mindie/3.1.0/mindie-service/bin/mindieservice_daemon',
                    '--config-file',str(path)],stdout=log,stderr=subprocess.STDOUT,env=env,process_group=0)
        until=time.monotonic()+a.startup_timeout
        status['stage']='loading_or_initializing';save()
        while True:
            if reserve and reserve.poll() is not None: raise RuntimeError('Reservation lost while loading model')
            if service.poll() is not None: raise RuntimeError(f'Service exited before ready: {service.returncode}')
            vendor_errors=[]
            for vf in Path('/root/mindie/log/debug').glob('mindie-llm_*.log'):
                if vf.stat().st_mtime>=status['started_unix']:
                    vt=vf.read_text(errors='replace')
                    if 'Error in load_weights:' in vt or 'fault happened in warmup' in vt:
                        dest=result/'vendor_logs';dest.mkdir(exist_ok=True);shutil.copy2(vf,dest/(vf.stem+'.txt'));vendor_errors.append(vt)
            if vendor_errors:
                combined='\n'.join(vendor_errors)
                status['failure_stage']='weight_loading' if 'Error in load_weights:' in combined else 'warmup'
                raise RuntimeError(f"Vendor reports failure during {status['failure_stage']}")
            if (result/'mindie.log').exists() and 'NPU out of memory. Tried to allocate' in (result/'mindie.log').read_text(errors='replace'):
                raise RuntimeError('NPU allocation OOM during model loading')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/v1/models',timeout=1) as r:
                    models=json.load(r)
                if not any(x.get('id')=='memory14b' for x in models.get('data',[])):
                    raise RuntimeError('Unexpected service on port')
                break
            except (OSError,ValueError):
                pass
            if time.monotonic()>until: raise RuntimeError('Service startup timed out')
            status['updated_unix']=time.time();save()
            snapshot(); time.sleep(2)
        status.update(status='ready',stage='service_ready',ready_unix=time.time()); save(); print('SERVICE READY',result,flush=True)
        if a.client_args:
            args=a.client_args[1:] if a.client_args[0]=='--' else a.client_args
            client_log=(result/'client.log').open('w')
            client=subprocess.Popen([sys.executable,str(EXP/'workload.py'),'--port',str(a.port),'--model','memory14b',
                          '--tokenizer',str(Path(a.model).resolve()),'--result',str(result),*args],stdout=client_log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while client.poll() is None:
                    if reserve and reserve.poll() is not None: raise RuntimeError('Reservation lost during workload')
                    if service.poll() is not None: raise RuntimeError('Service died during workload')
                    snapshot(); save(); time.sleep(3)
                status['client_exit_code']=client.returncode
                if client.returncode: raise RuntimeError(f'Client failed: {client.returncode}')
            finally: stop_group(client)
        status['status']='complete'; status['stage']='inference_completed' if a.client_args else 'service_ready'; status['finished_unix']=time.time(); save()
    except Exception as e:
        status.update(status='failed',error=repr(e),finished_unix=time.time()); save(); print(status,flush=True)
        return 1
    finally:
        stop_group(service); snapshot(); stop_group(reserve)
        for vf in Path('/root/mindie/log/debug').glob('mindie-llm*'):
            if vf.is_file() and vf.stat().st_mtime>=status['started_unix']:
                dest=result/'vendor_logs';dest.mkdir(exist_ok=True);shutil.copy2(vf,dest/(vf.stem+'.txt'))
        subprocess.run([sys.executable,str(ROOT/'experiments/ais-bench-50-config-ab/cleanup_stale_shm.py')],check=False)
    return 0

if __name__=='__main__': sys.exit(main())
