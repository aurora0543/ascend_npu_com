#!/usr/bin/env python3
"""Established Accelerate layer offload on NPU; separate backend from MindIE/ATB."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import signal
import faulthandler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--result',required=True)
    p.add_argument('--available-gib',type=float,default=24)
    p.add_argument('--resident-gib',type=int,default=16)
    p.add_argument('--output-tokens',type=int,default=32)
    p.add_argument('--requests',type=int,default=4)
    p.add_argument('--prompts');p.add_argument('--device',type=int,default=0)
    p.add_argument('--devices',help='Comma-separated fixed multi-NPU resources; default single --device')
    p.add_argument('--prompt',default='What is 2 + 3? Return the answer.')
    p.add_argument('--available-gib-list')
    p.add_argument('--resident-gib-list')
    p.add_argument('--answer-only',action='store_true',help='Append a fixed closed thinking prefix to the chat template on all paired trials')
    p.add_argument('--warmup-tokens',type=int,default=0)
    p.add_argument('--partition',choices=['auto','equal','aware'],default='auto')
    p.add_argument('--min-output-tokens',type=int,default=0)
    a=p.parse_args();faulthandler.register(signal.SIGUSR1);result=Path(a.result).resolve();result.mkdir(parents=True,exist_ok=True)
    devices=[int(x) for x in a.devices.split(',')] if a.devices else [a.device]
    a.device=devices[0]
    if (result/'status.json').exists():raise RuntimeError(f'Refusing to overwrite existing trial: {result}')
    (result/'arguments.json').write_text(json.dumps(vars(a),indent=2)+'\n')
    reserver=None;status={'status':'initializing','started_unix':time.time()};done=threading.Event()
    def save(): (result/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def monitor():
        while not done.is_set():
            with (result/'npu_memory.log').open('a') as f:
                f.write(f'\nUNIX={time.time()}\n');f.flush()
                subprocess.run(['npu-smi','info'],stdout=f,stderr=f,timeout=10)
            done.wait(3)
    monitor_thread=threading.Thread(target=monitor,daemon=True);monitor_thread.start()
    try:
        import torch
        import torch_npu
        from transformers import AutoConfig
        from transformers import AutoModelForCausalLM,AutoTokenizer
        save()
        if a.available_gib>0:
            ready=result/'reservation_ready.json'
            if ready.exists():ready.unlink()
            log=(result/'reservation.log').open('w')
            reserve_command=[sys.executable,str(Path(__file__).with_name('reserve_npu_memory.py')),
                '--devices',','.join(map(str,devices)),'--available-gib',str(a.available_gib),'--ready-file',str(ready)]
            if a.available_gib_list:reserve_command.extend(['--available-gib-list',a.available_gib_list])
            reserver=subprocess.Popen(reserve_command,stdout=log,stderr=log)
            until=time.monotonic()+90
            while not ready.exists():
                if reserver.poll() is not None:raise RuntimeError('Reserver died')
                if time.monotonic()>until:raise RuntimeError('Reserver timeout')
                time.sleep(1)
            status['reservation']=json.loads(ready.read_text())
            targets=[float(x) for x in a.available_gib_list.split(',')] if a.available_gib_list else [a.available_gib]*len(devices)
            if len(status['reservation'])!=len(devices) or any(abs(r['free_after_bytes']/1024**3-t)>.25 for r,t in zip(status['reservation'],targets)):raise RuntimeError('Invalid physical HBM reservation')
        torch.npu.set_device(a.device)
        load_start=time.perf_counter();status['status']='loading';save()
        tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
        device_map='auto'
        if a.partition!='auto':
            config=AutoConfig.from_pretrained(a.model,local_files_only=True)
            split=config.num_hidden_layers//2 if a.partition=='equal' else 8
            device_map={'model.embed_tokens':devices[0],'model.norm':devices[1],'model.rotary_emb':devices[0],'lm_head':devices[1]}
            device_map.update({f'model.layers.{i}':devices[0] if i<split else devices[1] for i in range(config.num_hidden_layers)})
        residents=[int(x) for x in a.resident_gib_list.split(',')] if a.resident_gib_list else [a.resident_gib]*len(devices)
        model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=False,
            torch_dtype=torch.float16,low_cpu_mem_usage=True,device_map=device_map,
            max_memory={**{d:f'{n}GiB' for d,n in zip(devices,residents)},'cpu':'20GiB'},
            attn_implementation='eager',offload_state_dict=True)
        model.eval()
        status.update(status='ready',active_npu_devices=sorted({int(v) for v in model.hf_device_map.values() if isinstance(v,int)}),load_seconds=time.perf_counter()-load_start,
                      device_map={k:str(v) for k,v in model.hf_device_map.items()})
        if len(devices)>1 and set(status['active_npu_devices'])!=set(devices):raise RuntimeError('Not all requested NPUs have model layers assigned')
        if a.partition!='auto' and any(str(v) in ['cpu','disk'] for v in model.hf_device_map.values()):raise RuntimeError('Partition-only trial must not offload to CPU/disk')
        status['backend_execution']='Transformers layer-wise sequential device map; not tensor parallel'
        status['parameter_devices']={str(d):sum(v.numel()*v.element_size() for v in model.parameters() if str(v.device)==f'npu:{d}') for d in devices}
        status['cpu_meta_parameter_count']=sum(v.numel() for v in model.parameters() if v.device.type=='meta')
        save();print(json.dumps(status),flush=True)
        prompts=([json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()] if a.prompts else
                 [{'question':a.prompt},
                  {'question':'Complete: The capital city of France is'},
                  {'question':'What is 7 times 8? Return the answer.'},
                  {'question':'Explain what a computer cache stores in one sentence.'}])
        from collections import Counter
        status['weight_elements_by_dtype']=dict(Counter(str(v.dtype) for v in model.parameters()))
        save()
        def encode_prompt(question):
            text=tokenizer.apply_chat_template([{'role':'user','content':question}],tokenize=False,add_generation_prompt=True)
            if a.answer_only:text+='<think>\n\n</think>\n\n'
            return tokenizer(text,add_special_tokens=False,return_tensors='pt').input_ids.to(f'npu:{a.device}')
        class TokenTimes:
            def __init__(self):self.first=True;self.times=[];self.ids=[]
            def put(self,value):
                if self.first:self.first=False;return
                self.times.append(time.perf_counter());self.ids.extend(value.reshape(-1).tolist())
                print(f'TOKEN {len(self.ids)} at {time.time()}',flush=True)
            def end(self):pass
        if a.warmup_tokens:
            warm=encode_prompt(a.prompt)
            with torch.inference_mode():model.generate(warm,attention_mask=torch.ones_like(warm),max_new_tokens=a.warmup_tokens,do_sample=False,use_cache=True,pad_token_id=tokenizer.eos_token_id)
            for d in devices:torch.npu.synchronize(d)
            print('WARMUP COMPLETE',flush=True)
        with (result/'outputs.jsonl').open('w') as f:
            for i in range(a.requests):
                if reserver and reserver.poll() is not None:raise RuntimeError('Reservation lost')
                item=prompts[i%len(prompts)];tokens=encode_prompt(item['question'])
                stream=TokenTimes();start=time.perf_counter()
                with torch.inference_mode():
                    out=model.generate(tokens,attention_mask=torch.ones_like(tokens),do_sample=False,
                           max_new_tokens=a.output_tokens,min_new_tokens=a.min_output_tokens,use_cache=True,pad_token_id=tokenizer.eos_token_id,streamer=stream)
                
                for d in devices:torch.npu.synchronize(d)
                elapsed=time.perf_counter()-start;ids=out[0,tokens.shape[1]:].cpu().tolist()
                row={'id':i,'prompt':item['question'],'reference_answer':item.get('answer'),
                     'input_tokens':tokens.shape[1],'output_tokens':len(ids),'output_ids':ids,
                     'content':tokenizer.decode(ids,skip_special_tokens=True),'e2e_ms':elapsed*1000,
                     'ended_with_eos':bool(ids and ids[-1]==tokenizer.eos_token_id),'at_output_limit':len(ids)==a.output_tokens,
                     'answer_only_prefix':a.answer_only,'generated_tokens_per_s':len(ids)/elapsed,
                     'ttft_ms':(stream.times[0]-start)*1000 if stream.times else None,
                     'tpot_ms':(stream.times[-1]-stream.times[0])*1000/(len(ids)-1) if len(ids)>1 else None,
                     'npu_peak_allocated_bytes':{str(d):torch.npu.max_memory_allocated(d) for d in devices},'success':True}
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();print(json.dumps(row,ensure_ascii=False),flush=True)
        status.update(status='complete',finished_unix=time.time());save()
    except Exception as e:
        status.update(status='failed',error=repr(e),finished_unix=time.time());save()
        import traceback;traceback.print_exc();return 1
    finally:
        if reserver:
            reserver.terminate()
            try:reserver.wait(timeout=15)
            except subprocess.TimeoutExpired:reserver.kill();reserver.wait()
        done.set();monitor_thread.join(timeout=12)
    return 0

if __name__=='__main__':sys.exit(main())
