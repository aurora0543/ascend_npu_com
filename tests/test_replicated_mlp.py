"""Validate that replicated arithmetic keeps both TP rounding boundaries."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class ReplicatedMLPTests(unittest.TestCase):
    @staticmethod
    def load_module():
        path=Path(__file__).resolve().parents[1]/'experiments/experiment5-local-mlp-recomputation/run.py'
        spec=importlib.util.spec_from_file_location('recomputation_run',path)
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'torch_npu':types.ModuleType('torch_npu')}):
            spec.loader.exec_module(module)
        return module

    def test_fp16_argmax_stabilizes_one_ulp_tie(self):
        module=self.load_module()
        scores=torch.tensor([[[25.0,25.015625,0.0]],
                             [[25.0,25.03125,0.0]]],dtype=torch.float16)
        # At 25, 25.015625 is one FP16 ULP away and ties by token ID;
        # 25.03125 is two ULPs away and remains the clear winner.
        self.assertEqual(module.stable_fp16_argmax(scores).flatten().tolist(),[0,1])

    def test_local_shards_match_tp_partial_sum(self):
        module=self.load_module()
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
