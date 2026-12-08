#!/usr/bin/env python3
"""Apply project evaluation criteria AFTER raw workload collection."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('result');p.add_argument('--ttft-ms',type=float,default=5000);p.add_argument('--tpot-ms',type=float,default=250)
p.add_argument('--output',required=True)
a=p.parse_args();root=Path(a.result);rounds=[]
for file in sorted(root.glob('stable*_requests.jsonl')):
    summary_file=file.with_name(file.name.replace('_requests.jsonl','_summary.json'))
    if not summary_file.exists():continue
    rows=[json.loads(l) for l in file.read_text().splitlines() if l.strip()]
    summary=json.loads(summary_file.read_text())
    good=sum(bool(r.get('success') and r.get('ttft_ms') is not None and r.get('tpot_ms') is not None and r['ttft_ms']<=a.ttft_ms and r['tpot_ms']<=a.tpot_ms) for r in rows)
    rounds.append({'file':file.name,**summary,'success_rate':summary['success']/len(rows),'joint_attainment':good/len(rows),
                   'goodput_requests_per_s':good/summary['duration_s'],
                   'confirmed_duration_and_sample_count':summary['duration_s']>=300 and len(rows)>=200})
result={'criteria':{'ttft_ms':a.ttft_ms,'tpot_ms':a.tpot_ms,'success_rate':.99,'joint_attainment':.95,'scope':'project document-assistant scenario, not an industry universal SLA'},'rounds':rounds}
Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
