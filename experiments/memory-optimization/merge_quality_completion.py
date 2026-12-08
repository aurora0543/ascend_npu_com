#!/usr/bin/env python3
"""Replace only the predeclared union of truncated items on BOTH paired arms."""
import json
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[2];out=root/'results/memory-methods/quality_completion'
policy=json.loads((out/'completion_policy.json').read_text());ids=policy['original_ids']
for label,folder in [('FP16','fp16-quality-reference'),('W8A8','w8a8-quality-reference')]:
 original={x['id']:x for x in map(json.loads,(root/'results/memory-dual-verified'/folder/'gsm8k16_r01_requests.jsonl').read_text().splitlines())}
 new={x['id']:x for x in map(json.loads,(out/label/'completion_r01_requests.jsonl').read_text().splitlines())}
 if len(new)!=len(ids):raise ValueError('Missing predeclared completion requests')
 for index,old_id in enumerate(ids):
  row=new[index]
  if row['prompt']!=original[old_id]['prompt']:raise ValueError('Prompt differs')
  row['id']=old_id;row['completion_rerun']=True;original[old_id]=row
 (out/f'{label}_merged.jsonl').write_text(''.join(json.dumps(original[i],ensure_ascii=False)+'\n' for i in sorted(original)))
subprocess.run([sys.executable,str(root/'experiments/memory-optimization/evaluate_quality.py'),'--baseline',str(out/'FP16_merged.jsonl'),'--candidate',str(out/'W8A8_merged.jsonl'),'--output',str(out/'paired_quality.json')],check=True)
