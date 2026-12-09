#!/usr/bin/env python3
import json, sys
from pathlib import Path
from transformers import AutoTokenizer
model, out = sys.argv[1:3]
tok=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
rows=[]
for i in range(16):
    tail=f"\nRequest {i}: Repeat the word network, separated by spaces, without stopping."
    prefix='Context: '+'network '*500
    question=prefix+tail
    for _ in range(10):
        n=len(tok.apply_chat_template([{'role':'user','content':question}],tokenize=True,add_generation_prompt=True))
        if n==256: break
        prefix='Context: '+'network '*max(0,500+(256-n))
        question=prefix+tail
    n=len(tok.apply_chat_template([{'role':'user','content':question}],tokenize=True,add_generation_prompt=True))
    if n!=256: raise RuntimeError(f'prompt {i} has {n} tokens')
    rows.append({'question':question,'chat_template_input_tokens':n})
Path(out).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
print(f'wrote {len(rows)} requests; exact chat template length=256')
