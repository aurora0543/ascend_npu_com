#!/usr/bin/env python3
"""Profile exactly one Qwen request after runner warmup and save generated IDs."""
import os
import sys
from pathlib import Path

if os.getenv("ATB_PROFILING_ENABLE") == "1":
    os.environ["PROFILING_FILEPATH"] = str(
        Path(os.environ["PROFILING_FILEPATH"]) / ("rank" + os.environ["LOCAL_RANK"]))

ATB_ROOT = Path(os.environ["ATB_ROOT"])
sys.path.insert(0, str(ATB_ROOT))
from atb_llm.models.qwen2.flash_causal_qwen2 import FlashQwen2ForCausalLM
from atb_llm.utils.env import ENV
from examples import run_pa
from examples.run_pa import PARunner, parse_arguments

# DAP and the patched row-parallel reduction both require the standard TP path.
FlashQwen2ForCausalLM.flash_comm_gate = lambda self, weights: False


original_decode = run_pa.decode_token

def capture_decode(req_list, tokenizer, skip_special_tokens=True):
    if ENV.rank == 0:
        print("GENERATED_TOKEN_IDS=" + repr([[int(token) for token in req.out_token_list] for req in req_list]), flush=True)
    return original_decode(req_list, tokenizer, skip_special_tokens)

run_pa.decode_token = capture_decode
args = parse_arguments()
rank = ENV.rank
runner = PARunner(rank=rank, world_size=ENV.world_size, local_rank=ENV.local_rank, **vars(args))
runner.warm_up()
words = int(os.environ.get("CHUNK_PROFILE_PROMPT_WORDS", "1600"))
prompt = " ".join(["communication"] * words)
print(f"PROFILE_REQUEST rank={rank} prompt_words={words}", flush=True)
texts, counts, elapsed = runner.infer(
    inputs=[prompt], batch_size=args.max_batch_size,
    max_output_length=args.max_output_length,
    ignore_eos=args.ignore_eos, is_chat_model=args.is_chat_model,
)
if rank == 0:
    print(f"PROFILE_RESULT seconds={elapsed:.6f} token_counts={counts} text={texts[0]!r}", flush=True)
