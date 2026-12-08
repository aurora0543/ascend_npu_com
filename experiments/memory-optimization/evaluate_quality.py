#!/usr/bin/env python3
"""Paired held-out GSM8K pilot; distinguish task score, truncation, and text agreement."""
import argparse
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re


def answer(row):
    # Never score an unfinished reasoning trace as a successful final answer.
    if not row.get('success') or row.get('finish_reason')=='length':return None
    text=row.get('content','')
    if '<think>' in text and '</think>' not in text:return None
    if '</think>' in text:text=text.rsplit('</think>',1)[-1]
    matches=re.findall(r'####\s*(-?\d[\d,]*(?:\.\d+)?)',text)
    if not matches:matches=re.findall(r'-?\d[\d,]*(?:\.\d+)?',text)
    return str(Decimal(matches[-1].replace(',','').rstrip('.')).normalize()) if matches else None


def wilson(k,n):
    if not n:return [None,None]
    z=1.96;p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,center-half),min(1,center+half)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);p.add_argument('--output',required=True)
    p.add_argument('--baseline-completion');p.add_argument('--candidate-completion')
    a=p.parse_args();read=lambda path: {r['id']:r for r in [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]}
    b=read(a.baseline);c=read(a.candidate)
    if b.keys()!=c.keys():raise ValueError('Paired sample IDs must match')
    rows=[]
    for key in sorted(b):
        x,y=b[key],c[key]
        if x['prompt']!=y['prompt'] or x['reference_answer']!=y['reference_answer']:raise ValueError('Paired prompts/references differ')
        reference=str(Decimal(x['reference_answer'].replace(',','')).normalize());ba=answer(x);ca=answer(y)
        rows.append({'id':key,'reference':reference,'baseline_answer':ba,'candidate_answer':ca,
                     'baseline_correct':ba==reference,'candidate_correct':ca==reference,
                     'baseline_truncated':x.get('finish_reason')=='length','candidate_truncated':y.get('finish_reason')=='length',
                     'text_exact_match':x.get('content','')==y.get('content','') and x.get('reasoning_content','')==y.get('reasoning_content','')})
    for model,path in [('baseline',a.baseline_completion),('candidate',a.candidate_completion)]:
        if path:
            rerun={json.loads(line)['prompt']:json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()}
            for row in rows:
                original_prompt=(b if model=='baseline' else c)[row['id']]['prompt']
                if original_prompt in rerun:
                    replacement=rerun[original_prompt]
                    if replacement['prompt']!=(b if model=='baseline' else c)[row['id']]['prompt']:raise ValueError('Completion prompt mismatch')
                    parsed=answer(replacement);row[model+'_answer']=parsed;row[model+'_correct']=parsed==row['reference'];row[model+'_truncated']=replacement.get('finish_reason')=='length';row[model+'_completion_budget']=replacement.get('max_output_tokens')
    n=len(rows);summary={'n':n,'task':'GSM8K held-out first-N pilot','generation_budget_tokens':next(iter(b.values()))['max_output_tokens'],
       'interpretation':'Small fixed pilot, not a full benchmark. Truncated or failed requests count as incorrect.'}
    for name in ['baseline','candidate']:
        correct=sum(r[name+'_correct'] for r in rows);summary[name]={'correct':correct,'accuracy':correct/n,'wilson_95':wilson(correct,n),'truncated':sum(r[name+'_truncated'] for r in rows)}
    summary['union_truncated_items_completed']=sum(bool(r.get('baseline_completion_budget') or r.get('candidate_completion_budget')) for r in rows)
    summary['accuracy_delta_candidate_minus_baseline']=summary['candidate']['accuracy']-summary['baseline']['accuracy']
    summary['exact_output_match_rate']=sum(r['text_exact_match'] for r in rows)/n
    summary['paired_discordant']={'baseline_only_correct':sum(r['baseline_correct'] and not r['candidate_correct'] for r in rows),'candidate_only_correct':sum(r['candidate_correct'] and not r['baseline_correct'] for r in rows)}
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'summary':summary,'rows':rows},indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
