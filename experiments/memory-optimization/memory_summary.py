#!/usr/bin/env python3
"""Summarize npu-smi sample peaks separately for reservation and model processes."""
import argparse,json,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('trial');a=p.parse_args();root=Path(a.trial)
text=(root/'npu_memory.log').read_text();samples=[]
for block in re.split(r'\n(?:UTC_)?UNIX=',text)[1:]:
    model=[];res=[];usage=[]
    for line in block.splitlines():
        m=re.search(r'\|\s*0\s+0\s+\|[^|]+\|\s*\d+\s+(\d+)\s*/\s*(\d+)',line)
        if m:usage.append(int(m[1]))
        m=re.search(r'\|\s*32\s+0\s+\|\s*(\d+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|',line)
        if m:
            if m[2].startswith('mindie'):model.append(int(m[3]))
            elif m[2]=='python3':res.append(int(m[3]))
    if usage:samples.append({'card_used_MiB':max(usage),'model_process_MiB':sum(model),'python_process_MiB':sum(res)})
output={'sample_count':len(samples),'note':'npu-smi labels MB, treated as MiB per device memory reporting; Python reservation distinguished by trial process evidence. Non-reservation includes card system overhead.',
        'peak_card_used_MiB':max([s['card_used_MiB'] for s in samples],default=None),
        'peak_model_process_MiB':max([s['model_process_MiB'] for s in samples],default=None),
        'peak_card_minus_python_MiB':max([s['card_used_MiB']-s['python_process_MiB'] for s in samples if s['model_process_MiB'] and s['python_process_MiB']],default=None)}
(root/'memory_summary.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
