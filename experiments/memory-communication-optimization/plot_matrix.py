#!/usr/bin/env python3
import json,sys
from pathlib import Path
import matplotlib.pyplot as plt
base=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent/'history/20261208-w8a8-ab-retry1'
src=base/'summary_long.json'
if not src.exists(): raise SystemExit('summary not ready')
data=json.loads(src.read_text())
cells=['baseline-b8','batch-b16','prefix-b8','combined-b16-prefix']
labels=['Baseline\n(batch 8)','Batching\n(batch 16)','Prefix cache\n(batch 8)','Prefix+batch\n(batch 16)']
colors=['#577590','#43aa8b','#f9c74f','#f9844a']
fig,axes=plt.subplots(1,3,figsize=(14,4.4))
for ax,key,title,ylabel in zip(axes,['ttft_p95_ms','tpot_p95_ms','output_tokens_per_s'],['TTFT p95','TPOT p95','Output throughput'],['ms','ms','token/s']):
 vals=[];err=[]
 for c in cells:
  x=data.get(c,{}).get(key,{})
  med=x.get('median',0);vals.append(med);err.append(max(med-x.get('min',med),x.get('max',med)-med))
 ax.bar(range(4),vals,color=colors,yerr=err,capsize=3)
 ax.set_title(title);ax.set_ylabel(ylabel);ax.set_xticks(range(4),labels,fontsize=8);ax.grid(axis='y',alpha=.25)
 for i,v in enumerate(vals):
  if v: ax.text(i,v,f'{v:.1f}',ha='center',va='bottom',fontsize=8)
fig.suptitle('14B W8A8 Serving Optimization (median; whiskers=min–max)')
fig.tight_layout()
out=Path(__file__).resolve().parent/'results/w8a8_collaboration_ab.png';out.parent.mkdir(exist_ok=True);fig.savefig(out,dpi=180);print(out)
