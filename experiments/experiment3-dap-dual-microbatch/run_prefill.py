"""One output token for two identical seven-token requests on Qwen TP=2."""
import json
import os
from pathlib import Path
import sys

import torch

root = Path(os.environ["ATB_ROOT"])
arm = os.environ["PREFILL_ARM"]
out = Path(os.environ["PREFILL_OUTPUT"])
rank = int(os.environ["LOCAL_RANK"])
os.environ["PROFILING_FILEPATH"] = str(out / f"rank{rank}")
sys.path.insert(0, str(root))
from atb_llm.models.qwen2.flash_causal_qwen2 import FlashQwen2ForCausalLM
from atb_llm.utils.env import ENV
from examples.run_pa import PARunner, parse_arguments


# DAP and the patched row-parallel reduction both require the standard TP path.
FlashQwen2ForCausalLM.flash_comm_gate = lambda self, weights: False


def main():
    config = json.loads((root / "atb_llm/conf/config.json").read_text())
    # MindIE 3.1 rejects micro_batch together with MC2. Disable MC2 for both
    # arms so the standard and DAP runs differ only in the micro_batch switch.
    config["llm"]["ccl"]["enable_mc2"] = "false"
    config["llm"]["stream_options"]["micro_batch"] = arm == "dap"
    config_path = out / f"config-rank{rank}.json"
    config_path.write_text(json.dumps(config))
    config_path.chmod(0o640)
    args = parse_arguments()
    runner = PARunner(**dict(vars(args), llm_config_path=str(config_path),
                             rank=ENV.rank, world_size=ENV.world_size, local_rank=ENV.local_rank))
    runner.warm_up()
    model = runner.model
    calls = 0

    def paired_forward(input_ids, position_ids, is_prefill, kv_cache, block_tables,
                       slots, input_lengths, max_seq_len, lm_head_indices=None, **kwargs):
        nonlocal calls
        if not is_prefill or input_lengths.tolist() != [7, 7]:
            raise RuntimeError("Expected two seven-token prefills in one batch")
        # Keep each request's cache addresses and use local final-token indices.
        indices = [torch.tensor([6], dtype=torch.long, device=input_ids.device) for _ in range(2)]
        outputs = model.dap_forward(
            input_ids=input_ids.split(7), position_ids=position_ids.split(7),
            is_prefill=[True, True], kv_cache=kv_cache, block_tables=block_tables.split(1),
            slots=slots.split(7), input_lengths=input_lengths.split(1), max_seq_len=[7, 7],
            lm_head_indices=indices, dap_kwargs=[{}, {}])
        calls += 1
        return torch.cat(outputs, dim=0)

    if arm == "dap":
        if not model.model.enable_dap:
            raise RuntimeError("Qwen did not enable its DAP graph")
        model.forward = paired_forward
    prompt = runner.tokenizer.encode(" communication", add_special_tokens=False)
    inputs = [torch.full((7,), prompt[0], dtype=torch.long) for _ in range(2)]
    records = []
    timings = []
    for repetition in range(1, 6):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        baseline_allocated = torch.npu.memory_allocated()
        texts, counts, seconds = runner.infer(inputs=inputs, batch_size=2, max_output_length=1,
                                        ignore_eos=True, is_chat_model=False)
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        if rank == 0:
            if len(texts) != 2:
                raise RuntimeError("Missing paired outputs")
            timings.append(seconds)
            records.append(dict(texts=texts, counts=counts))
        print("PREFILL_COST " + json.dumps(dict(arm=arm, rank=rank, repetition=repetition,
              seconds=seconds, baseline_allocated_bytes=baseline_allocated,
              peak_allocated_bytes=peak,
              peak_over_baseline_bytes=max(0, peak-baseline_allocated))), flush=True)
    if arm == "dap" and calls != 5:
        raise RuntimeError(f"rank {rank}: expected 5 paired DAP forwards, got {calls}")
    if rank == 0:
        (out / "timing.json").write_text(json.dumps(timings))
        (out / "outputs.json").write_text(json.dumps(records, ensure_ascii=False))


if __name__ == "__main__":
    main()
