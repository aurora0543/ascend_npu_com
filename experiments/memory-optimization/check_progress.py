#!/usr/bin/env python3
"""Inspect persisted progress without sending inference or altering running trials."""
import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',default='results/memory-verified');a=p.parse_args();root=Path(a.root)
report={'checked_unix':time.time(),'trials':[]}
for status_file in sorted(root.glob('*/status.json')):
    status=json.loads(status_file.read_text());folder=status_file.parent
    rounds=[]
    for f in sorted(folder.glob('*_r*_requests.jsonl')):
        count=0;success=0;last=None
        for line in f.open():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            count+=1;success+=bool(r.get('success'));last=r.get('finished_unix')
        summary_file=f.with_name(f.name.replace('_requests.jsonl','_summary.json'))
        rounds.append({'file':f.name,'count':count,'success':success,'last_finish_unix':last,'complete':summary_file.exists()})
    report['trials'].append({'trial':folder.name,'status':status['status'],'heartbeat_age_s':time.time()-status.get('updated_unix',status['started_unix']),'rounds':rounds})
(root/'progress.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
