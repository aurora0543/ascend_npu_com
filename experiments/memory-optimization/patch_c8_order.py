#!/usr/bin/env python3
"""Apply/revert only the observed Python KV-registration lifetime bug. No operator build."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('action',choices=['apply','restore'])
p.add_argument('--file',default='/usr/local/Ascend/atb-models/atb_llm/models/qwen2/flash_causal_qwen2.py')
p.add_argument('--evidence',required=True)
a=p.parse_args();target=Path(a.file);evidence=Path(a.evidence);evidence.mkdir(parents=True,exist_ok=True)
original=evidence/'flash_causal_qwen2.original.py'
metadata=evidence/'patch.json'
sha=lambda x: hashlib.sha256(x).hexdigest()
if a.action=='apply':
 if original.exists():raise SystemExit('Backup exists; inspect or restore before applying again')
 raw=target.read_bytes();s=raw.decode()
 old='''            if self.soc_info.need_nz and self.adapter_manager is None:
                del layer.attn
                del layer.ln_2
                del layer.mlp
            if self.config.quantization_config.kv_quant_type is not None:
                weight_wrapper.register_layer_kvquant(layer)
            if self.config.quantization_config.fa_quant_type is not None:
                weight_wrapper.register_layer_qkvquant(layer)
'''
 new='''            if self.config.quantization_config.kv_quant_type is not None:
                weight_wrapper.register_layer_kvquant(layer)
            if self.config.quantization_config.fa_quant_type is not None:
                weight_wrapper.register_layer_qkvquant(layer)
            if self.soc_info.need_nz and self.adapter_manager is None:
                del layer.attn
                del layer.ln_2
                del layer.mlp
'''
 matches=s.count(old)
 if matches!=2:raise SystemExit(f'Unexpected installed source: {matches} matching blocks')
 changed=s.replace(old,new);original.write_bytes(raw)
 (evidence/'registration_order.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),changed.splitlines(True),fromfile=str(target),tofile=str(target))))
 metadata.write_text(json.dumps({'file':str(target),'before_sha256':sha(raw),'after_sha256':sha(changed.encode()),'blocks':matches},indent=2)+'\n')
 target.write_text(changed)
else:
 m=json.loads(metadata.read_text())
 if sha(target.read_bytes())!=m['after_sha256']:raise SystemExit('Installed file changed after patch; refusing to overwrite')
 target.write_bytes(original.read_bytes())
 m['restored']=True;metadata.write_text(json.dumps(m,indent=2)+'\n')
print(a.action,target)
