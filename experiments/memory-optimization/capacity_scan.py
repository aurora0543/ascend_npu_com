#!/usr/bin/env python3
"""Paired TP2 HBM scan with identical communication/KV/workload settings."""
import argparse,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',default='results/memory-capacity-scan');p.add_argument('--capacities',default='14,16,18,20,22,24')
p.add_argument('--hccl-mib',default='120');a=p.parse_args();raise SystemExit('Capacity scanning cancelled by user; use existing evidence only')
out=(ROOT/a.root).resolve();out.mkdir(parents=True,exist_ok=True)
models={'fp16':'DeepSeek-R1-Distill-Qwen-14B-FP16','w8a8':'DeepSeek-R1-Distill-Qwen-14B-W8A8'}
config={'devices':[0,1],'tp':2,'capacities_gib':[float(x) for x in a.capacities.split(',')],'HCCL_BUFFSIZE':a.hccl_mib,'kv_gib':1,'batch':4,'input_tokens':256,'output_tokens':64,'requests':8,'concurrency':4,'note':'identical configuration; capacities are reservation targets, actual per-card free bytes recorded'}
(out/'scan_config.json').write_text(json.dumps(config,indent=2)+'\n')
rows=[]
for cap in config['capacities_gib']:
 for label,model in models.items():
  folder=out/f'{label}-tp2-{cap:g}gib';statusfile=folder/'status.json'
  if not statusfile.exists():
   env=os.environ.copy();env.update(HCCL_BUFFSIZE=a.hccl_mib,PYTORCH_NPU_ALLOC_CONF='expandable_segments:False')
   cmd=['bash',str(ROOT/'experiments/memory-optimization/trial_env.sh'),'--devices','0,1','--available-gib',str(cap),'--kv-gib','1','--batch','4','--seq-cap','768','--input-cap','384','--prefill-tokens','512','--output-tokens','64','--startup-timeout','240','--model',str(ROOT/'models'/model),'--result',str(folder),'--client-args','--requests','8','--concurrency','4','--input-tokens','256','--output-tokens','64','--warmup','1']
   print('START',label,cap,time.time(),flush=True)
   with (out/f'{folder.name}.driver.txt').open('w') as log:
    run=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  status=json.loads(statusfile.read_text()) if statusfile.exists() else {'status':'failed','error':'No trial status'}
  text=(folder/'mindie.log').read_text(errors='replace') if (folder/'mindie.log').exists() else ''
  row={'model':label,'target_free_gib':cap,'status':status['status'],'error':status.get('error'),'trial':str(folder.relative_to(ROOT)),
       'actual_free_gib':[r['free_after_bytes']/1024**3 for r in status.get('reservation',[])],
       'service_ready':'ready_unix' in status,'inference_completed':status['status']=='complete',
       'classification':'inference_completed' if status['status']=='complete' else ('weight_loading_oom' if status.get('failure_stage')=='weight_loading' or 'NPU allocation OOM during model loading' in status.get('error','') else 'initialization_failed_or_timeout')}
  metric=folder/'performance_r01_summary.json'
  if metric.exists():row['metrics']=json.loads(metric.read_text())
  rows.append(row);(out/'scan_results.json').write_text(json.dumps(rows,indent=2)+'\n');print('RESULT',json.dumps(row),flush=True)
 # Once both succeed, higher capacities add no information to this coarse scan.
 if len(rows)>=2 and all(r['inference_completed'] for r in rows[-2:]):break
(out/'SCAN_COMPLETE').write_text(str(time.time())+'\n')
