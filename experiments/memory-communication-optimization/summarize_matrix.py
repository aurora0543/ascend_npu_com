#!/usr/bin/env python3
import csv,json,statistics,sys
from pathlib import Path
base=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent/'history/20261208-w8a8-ab-retry1'
rows=[]
for cell in ['baseline-b8','batch-b16','prefix-b8','combined-b16-prefix']:
 for rep in range(1,4):
  d=base/cell/f'r{rep}'
  status=json.loads((d/'status.json').read_text()) if (d/'status.json').exists() else {'status':'missing'}
  files=list(d.glob(f'{cell}_r*_summary.json'))
  if not files:
   rows.append({'cell':cell,'rep':rep,'status':status.get('status'),'data':'missing'}); continue
  sums=[json.loads(p.read_text()) for p in files]
  for i,s in enumerate(sums,1):
   rows.append({'cell':cell,'rep':rep,'round':i,'status':status.get('status'),'requests':s['requests'],'success':s['success'],'duration_s':s['duration_s'],'requests_per_s':s['requests_per_s'],'output_tokens_per_s':s['successful_output_tokens_per_s'],'ttft_p50_ms':s['ttft_ms']['p50'],'ttft_p95_ms':s['ttft_ms']['p95'],'tpot_p50_ms':s['tpot_ms']['p50'],'tpot_p95_ms':s['tpot_ms']['p95'],'e2e_p95_ms':s['e2e_ms']['p95']})
with (base/'summary_long.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
summary={}
for cell in ['baseline-b8','batch-b16','prefix-b8','combined-b16-prefix']:
 rr=[r for r in rows if r['cell']==cell and r.get('requests')]
 if not rr: summary[cell]={'completed_rounds':0};continue
 summary[cell]={'completed_rounds':len(rr),'requests':sum(r['requests'] for r in rr),'success':sum(r['success'] for r in rr)}
 for k in ['requests_per_s','output_tokens_per_s','ttft_p50_ms','ttft_p95_ms','tpot_p50_ms','tpot_p95_ms','e2e_p95_ms']:
  vals=[r[k] for r in rr];summary[cell][k]={'median':statistics.median(vals),'min':min(vals),'max':max(vals)}
(base/'summary_long.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
