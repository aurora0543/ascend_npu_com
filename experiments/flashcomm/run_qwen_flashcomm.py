#!/usr/bin/env python3
"""Run one long-prefill Qwen TP inference with FlashComm forced on or off."""

import os
import sys
from pathlib import Path

if os.getenv("ATB_PROFILING_ENABLE") == "1":
    os.environ["PROFILING_FILEPATH"] = str(
        Path(os.environ["PROFILING_FILEPATH"]) / ("rank" + os.environ["LOCAL_RANK"]))

ATB_ROOT = Path(os.getenv("ATB_ROOT", "/usr/local/Ascend/atb-models"))
sys.path.insert(0, str(ATB_ROOT))

from atb_llm.utils.env import ENV
from atb_llm.utils.log import logger, print_log
from atb_llm.models.qwen2.flash_causal_qwen2 import FlashQwen2ForCausalLM
from atb_llm.models.base.inputs_modifier.flash_comm_modifier import FlashCommModifier

force = os.getenv("FLASH_COMM_FORCE", "")
if force not in ("0", "1"):
    raise ValueError("Set FLASH_COMM_FORCE=0 or 1")
original_gate = FlashQwen2ForCausalLM.flash_comm_gate


def forced_gate(self, weights):
    default = original_gate(self, weights)
    selected = force == "1"
    print(f"FLASHCOMM_GATE rank={self.tp_rank} default={default} forced={selected} "
          f"soc={self.soc_info.soc_version} backend={self.soc_info.communication_backend}", flush=True)
    return selected


FlashQwen2ForCausalLM.flash_comm_gate = forced_gate
original_modify = FlashCommModifier.modify_inputs


def log_modify(self, inputs, is_prefill, runtime_param):
    original_modify(self, inputs, is_prefill, runtime_param)
    print(f"FLASHCOMM_ACTIVE rank={self.tp_rank} active={self.active} prefill={is_prefill} "
          f"tokens={inputs[0].shape[0]} hidden={self.hidden_size}", flush=True)


FlashCommModifier.modify_inputs = log_modify

from examples.run_pa import PARunner, parse_arguments

args = parse_arguments()
rank = ENV.rank
input_dict = {"rank": rank, "world_size": ENV.world_size, "local_rank": ENV.local_rank, **vars(args)}
prompt_words = int(os.getenv("FLASH_COMM_PROMPT_WORDS", "1600"))
prompt = " ".join(["communication"] * prompt_words)
inputs = [prompt]

runner = PARunner(**input_dict)
print_log(rank, logger.info, f"runner ready; flashcomm force={force}, prompt_words={prompt_words}")
runner.warm_up()
token_ids = runner.tokenizer([prompt], return_tensors="pt", truncation=False)["input_ids"][0]
print(f"PROMPT_TOKEN_COUNT={len(token_ids)}", flush=True)
texts, counts, elapsed = runner.infer(
    inputs=inputs,
    batch_size=args.max_batch_size,
    max_output_length=args.max_output_length,
    ignore_eos=args.ignore_eos,
    is_chat_model=args.is_chat_model,
)
if rank == 0:
    print(f"RESULT_FLASHCOMM force={force} seconds={elapsed:.6f} tokens={counts} text={texts}", flush=True)
