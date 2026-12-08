#!/usr/bin/env python3
"""Archive only actual trial evidence and checkpoint metadata, never checkpoint tensors."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='results/memory-verified');p.add_argument('--archive',required=True)
a=p.parse_args();src=Path(a.source).resolve();dst=Path(a.archive).resolve();dst.mkdir(parents=True,exist_ok=True)
manifest={}
for file in src.rglob('*'):
    if not file.is_file() or file.suffix not in {'.json','.jsonl','.log','.txt','.csv','.patch','.py'}:continue
    if file.stat().st_size>32*1024**2:continue
    rel=file.relative_to(src)
    # Read-only original vendor source is retained as a patch rather than vendored wholesale.
    if file.name.endswith('.original.py'):continue
    if file.suffix=='.log':rel=rel.with_suffix('.txt')
    target=dst/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,target)
    manifest[str(rel)]={'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'bytes':target.stat().st_size}
versions={}
for package in ['torch','torch-npu','transformers','accelerate','msmodelslim']:
    try:versions[package]=importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:pass
(dst/'software_versions.json').write_text(json.dumps(versions,indent=2)+'\n')
(dst/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
root=Path(__file__).resolve().parents[2];(dst/'git_revision.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True))
model_meta=dst/'checkpoint_metadata';model_meta.mkdir(exist_ok=True)
for model in (root/'models').glob('DeepSeek-R1-Distill-Qwen-14B*'):
    target=model_meta/model.name;target.mkdir(exist_ok=True)
    for name in ['config.json','quant_model_description.json','quant_model_weight_w8a8.safetensors.index.json','model.safetensors.index.json','tokenizer_config.json','generation_config.json']:
        if (model/name).exists():shutil.copy2(model/name,target/name)
    (target/'files.json').write_text(json.dumps({f.name:f.stat().st_size for f in model.iterdir() if f.is_file()},indent=2)+'\n')
print(dst,'archived files',len(manifest))
