"""Validate that replicated arithmetic keeps both TP rounding boundaries."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class ReplicatedMLPTests(unittest.TestCase):
    def test_local_shards_match_tp_partial_sum(self):
        path=Path(__file__).resolve().parents[1]/'experiments/experiment5-local-mlp-recomputation/run.py'
        spec=importlib.util.spec_from_file_location('recomputation_run',path)
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'torch_npu':types.ModuleType('torch_npu')}):
            spec.loader.exec_module(module)
        torch.manual_seed(7)
        mlp=torch.nn.Module()
        mlp.gate_proj=torch.nn.Linear(8,16,bias=False,dtype=torch.float16)
        mlp.up_proj=torch.nn.Linear(8,16,bias=False,dtype=torch.float16)
        mlp.down_proj=torch.nn.Linear(16,8,bias=False,dtype=torch.float16)
        mlp.act_fn=torch.nn.functional.silu
        hidden=torch.randn(2,3,8,dtype=torch.float16)
        shards=[]
        for rank in (0,1):
            gate=mlp.gate_proj.weight.chunk(2,0)[rank].contiguous()
            up=mlp.up_proj.weight.chunk(2,0)[rank].contiguous()
            down=mlp.down_proj.weight.chunk(2,1)[rank].contiguous()
            shards.append(torch.nn.functional.linear(
                mlp.act_fn(torch.nn.functional.linear(hidden,gate))*
                torch.nn.functional.linear(hidden,up),down))
        module.replicate_mlp(mlp)
        actual=mlp(hidden)
        for projections in mlp.local_shards:
            for projection in projections:
                self.assertTrue(projection.weight.is_contiguous())
        self.assertTrue(torch.equal(actual,shards[0]+shards[1]))
        self.assertEqual(sum(p.numel() for p in mlp.parameters()), 3*8*16)
        self.assertFalse(hasattr(mlp, "down_proj"))


if __name__=='__main__': unittest.main()
