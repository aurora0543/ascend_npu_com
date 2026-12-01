"""Compare two real Qwen requests, separately and via native ATB batching."""
import json
import time

import torch
import torch_npu
import os
from pathlib import Path
import sys

if os.getenv("ATB_PROFILING_ENABLE") == "1":
    os.environ["PROFILING_FILEPATH"] = str(
        Path(os.environ["PROFILING_FILEPATH"]) / ("rank" + os.environ["LOCAL_RANK"]))

sys.path.insert(0, str(Path(os.getenv("ATB_ROOT", "/usr/local/Ascend/atb-models"))))
from atb_llm.utils.env import ENV
from examples.run_pa import PARunner, parse_arguments


def main():
    args = parse_arguments()
    if args.max_batch_size != 2:
        raise ValueError("Use --max_batch_size 2 for both arms")
    runner = PARunner(**{**vars(args), "rank": ENV.rank, "world_size": ENV.world_size,
                         "local_rank": ENV.local_rank})
    prompts = ["Answer in one sentence: describe the color red.",
               "Answer in one sentence: describe the color blue."]
    lengths = [len(runner.tokenizer(p)["input_ids"]) for p in prompts]
    if lengths[0] != lengths[1]:
        raise ValueError(f"Choose equal-length prompts for this tokenizer: {lengths}")
    runner.warm_up()
    expected = None
    rounds = int(os.getenv("BATCH_CONTROL_ROUNDS", "1"))
    if rounds < 1:
        raise ValueError("BATCH_CONTROL_ROUNDS must be positive")
    order = ("separate", "batch", "batch", "separate") * rounds
    for turn, arm in enumerate(order):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        baseline_allocated = torch.npu.memory_allocated()
        started = time.monotonic()
        texts, counts, total = [], [], 0.0
        for group in ([[p] for p in prompts] if arm == "separate" else [prompts]):
            out, sizes, seconds = runner.infer(inputs=group, batch_size=len(group),
                max_output_length=args.max_output_length, ignore_eos=args.ignore_eos,
                is_chat_model=args.is_chat_model)
            if ENV.rank == 0:
                texts.extend(out)
                previous_total = 0
                for size in sizes:
                    if isinstance(size, (tuple, list)):
                        cumulative = int(size[-1])
                        counts.append(cumulative - previous_total)
                        previous_total = cumulative
                    else:
                        counts.append(int(size))
                total += seconds
        torch.npu.synchronize()
        print("BATCH_COST " + json.dumps(dict(turn=turn, arm=arm, rank=ENV.rank,
              elapsed_s=time.monotonic()-started, baseline_allocated_bytes=baseline_allocated,
              peak_allocated_bytes=torch.npu.max_memory_allocated(),
              peak_over_baseline_bytes=max(0, torch.npu.max_memory_allocated()-baseline_allocated))), flush=True)
        if ENV.rank == 0:
            record = dict(turn=turn, arm=arm, prompt_token_lengths=lengths,
                          seconds=total, generated_counts=counts, texts=texts)
            print("BATCH_CONTROL " + json.dumps(record, ensure_ascii=False), flush=True)
            if len(texts) != 2 or len(counts) != 2:
                raise RuntimeError("Missing per-request output")
            if expected is None:
                expected = (texts, counts)
            elif expected != (texts, counts):
                raise RuntimeError("Batching changed output text or length")


if __name__ == "__main__":
    main()
