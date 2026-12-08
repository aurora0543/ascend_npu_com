#!/usr/bin/env python3
"""Save streamed content and raw request/token timings; thresholds are evaluated separately."""
import argparse
import concurrent.futures
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request


def percentile(values, q):
    if not values: return None
    v=sorted(values); x=(len(v)-1)*q; lo=math.floor(x); hi=math.ceil(x)
    return v[lo]+(v[hi]-v[lo])*(x-lo)


def request(port,model,prompt,max_tokens,index,tokenizer,ignore_eos):
    started=time.time(); begin=time.perf_counter(); first=None; events=[]; content=[]; reasoning=[]; usage={}; finish=None
    body={'model':model,'messages':[{'role':'user','content':prompt}], 'max_tokens':max_tokens,
          'stream':True,'temperature':0.0,'top_p':1.0,'seed':1234,'stream_options':{'include_usage':True}}
    if ignore_eos: body['ignore_eos']=True
    row={'id':index,'prompt':prompt,'started_unix':started,'max_output_tokens':max_tokens,'success':False}
    try:
        req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=600) as response:
            for raw in response:
                line=raw.decode().strip()
                if not line.startswith('data:'): continue
                payload=line[5:].strip()
                if payload=='[DONE]': break
                x=json.loads(payload)
                if x.get('error'): raise RuntimeError(str(x['error']))
                if x.get('usage'): usage=x['usage']
                for choice in x.get('choices',[]):
                    if choice.get('finish_reason') is not None: finish=choice['finish_reason']
                    delta=choice.get('delta',{}); c=delta.get('content') or ''; r=delta.get('reasoning_content') or ''
                    if c or r:
                        now=time.perf_counter()
                        if first is None:first=now
                        events.append((now-begin)*1000);content.append(c);reasoning.append(r)
        text=''.join(content); thought=''.join(reasoning)
        retokenized=len(tokenizer.encode(thought+text,add_special_tokens=False))
        count=usage.get('completion_tokens')
        source='server_usage'
        if not isinstance(count,int) or count<=0: count=retokenized;source='retokenized_output'
        elapsed=(time.perf_counter()-begin)*1000
        ttft=(first-begin)*1000 if first is not None else None
        row.update(success=bool(count>0 and finish is not None and first is not None),content=text,reasoning_content=thought,
                   output_tokens=count,output_token_source=source,retokenized_output_tokens=retokenized,
                   input_tokens=usage.get('prompt_tokens'),ttft_ms=ttft,e2e_ms=elapsed,
                   tpot_ms=(elapsed-ttft)/(count-1) if count>1 and ttft is not None else None,
                   stream_event_times_ms=events,finish_reason=finish,usage=usage,
                   stream_event_gaps_ms=[b-a for a,b in zip(events,events[1:])])
    except Exception as e:row.update(error=repr(e),e2e_ms=(time.perf_counter()-begin)*1000)
    row['finished_unix']=time.time();return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=1025);p.add_argument('--model',default='memory14b')
    p.add_argument('--tokenizer',required=True);p.add_argument('--result',required=True)
    p.add_argument('--concurrency',type=int,default=1);p.add_argument('--requests',type=int,default=8)
    p.add_argument('--min-seconds',type=int,default=0);p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--input-tokens',type=int,default=256);p.add_argument('--output-tokens',type=int,default=64)
    p.add_argument('--plan',help='JSON list of workload argument lists, executed sequentially')
    p.add_argument('--prompts',help='JSONL: question, optional answer; takes precedence over synthetic workload')
    p.add_argument('--label',default='performance');p.add_argument('--warmup',type=int,default=2)
    a=p.parse_args()
    if a.plan:
        import subprocess,sys
        for phase in json.loads(Path(a.plan).read_text()):
            subprocess.run([sys.executable,__file__,'--port',str(a.port),'--model',a.model,'--tokenizer',a.tokenizer,'--result',a.result,*phase],check=True)
        return
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,trust_remote_code=False,local_files_only=True)
    result=Path(a.result);result.mkdir(parents=True,exist_ok=True)
    if a.prompts:prompts=[json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()]
    else:
        # Construct exact chat-template token length, retaining a distinct request tail.
        prompts=[]
        for i in range(max(a.concurrency,16)):
            head='Context: '+'network '*max(0,a.input_tokens-40)
            question=f'{head}\nRequest {i}: Repeat the word network, separated by spaces, without stopping.'
            n=len(tokenizer.apply_chat_template([{'role':'user','content':question}],tokenize=True,add_generation_prompt=True))
            if n>a.input_tokens:head='Context: '+'network '*max(0,a.input_tokens-40-(n-a.input_tokens))
            elif n<a.input_tokens:head+='network '*(a.input_tokens-n)
            question=f'{head}\nRequest {i}: Repeat the word network, separated by spaces, without stopping.'
            measured=len(tokenizer.apply_chat_template([{'role':'user','content':question}],tokenize=True,add_generation_prompt=True))
            prompts.append({'question':question,'chat_template_input_tokens':measured})
    (result/f'{a.label}_workload.json').write_text(json.dumps({'arguments':vars(a),'prompts':prompts},indent=2)+'\n')
    for i in range(a.warmup):
        r=request(a.port,a.model,prompts[0]['question'],min(16,a.output_tokens),f'warmup-{i}',tokenizer,not a.prompts)
        with (result/f'{a.label}_warmup.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        if not r['success']:raise RuntimeError(f'Warmup failed: {r}')
    for round_id in range(a.rounds):
        rows=[];start=time.perf_counter();next_id=0
        path=result/f'{a.label}_r{round_id+1:02d}_requests.jsonl'
        if path.exists():raise RuntimeError(f'Refusing to overwrite {path}')
        with path.open('w') as out, concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            pending={}
            def submit():
                nonlocal next_id
                index=next_id;next_id+=1; item=prompts[index%len(prompts)]
                future=pool.submit(request,a.port,a.model,item['question'],a.output_tokens,index,tokenizer,not a.prompts)
                pending[future]=item
            for _ in range(min(a.concurrency,a.requests)):submit()
            while pending:
                done,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    item=pending.pop(future);row=future.result()
                    if 'answer' in item:row['reference_answer']=item['answer']
                    if 'chat_template_input_tokens' in item:row['expected_input_tokens']=item['chat_template_input_tokens']
                    rows.append(row);out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush()
                    if len(rows)%50==0:print(f'{a.label} round={round_id+1} completed={len(rows)} elapsed_s={time.perf_counter()-start:.1f}',flush=True)
                    if next_id<a.requests or time.perf_counter()-start<a.min_seconds:submit()
        duration=time.perf_counter()-start
        summary={'requests':len(rows),'success':sum(x['success'] for x in rows),'duration_s':duration,
                 'concurrency':a.concurrency,'requests_per_s':len(rows)/duration,
                 'successful_output_tokens_per_s':sum(x.get('output_tokens',0) for x in rows if x['success'])/duration}
        for key in ['ttft_ms','tpot_ms','e2e_ms']:
            values=[x[key] for x in rows if x['success'] and x.get(key) is not None]
            summary[key]={'mean':statistics.mean(values) if values else None,'p50':percentile(values,.5),'p95':percentile(values,.95),'p99':percentile(values,.99)}
        summary['note']='raw metrics only; no performance thresholds applied during collection'
        (result/f'{a.label}_r{round_id+1:02d}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary),flush=True)
        if not summary['success']:raise RuntimeError('All requests failed')

if __name__=='__main__':main()
