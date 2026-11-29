#!/usr/bin/env python3
"""Run a fixed prompt repeatedly through the installed ATB-Models runner."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATB_ROOT = Path(os.getenv('ATB_ROOT', '/usr/local/Ascend/atb-models'))
sys.path.insert(0, str(ATB_ROOT))
if os.getenv('USE_PP_OVERLAY') == '1':
    sys.path.insert(0, str(HERE / 'pp_overlay'))

from atb_llm.utils.env import ENV
from atb_llm.utils.file_utils import safe_open, safe_readlines
from atb_llm.utils.log import logger, print_log

from examples.run_pa import PARunner, parse_arguments

args = parse_arguments()
rank = ENV.rank
input_dict = {'rank': rank, 'world_size': ENV.world_size, 'local_rank': ENV.local_rank, **vars(args)}
if os.getenv('LLM_CONFIG_PATH'):
    input_dict['llm_config_path'] = os.environ['LLM_CONFIG_PATH']
if args.input_dict:
    infer_inputs = args.input_dict
elif args.input_ids:
    infer_inputs = args.input_ids
else:
    infer_inputs = args.input_texts
if args.is_chat_model and args.input_file:
    with safe_open(args.input_file, 'r', encoding='utf-8') as handle:
        infer_inputs = [json.loads(line) for line in safe_readlines(handle)]

runner = PARunner(**input_dict)
print(f"RESULT_CONFIG rank={rank} hccl_buffer={runner.model.mapping.hccl_buffer} "
      f"llm_config_path={os.getenv('LLM_CONFIG_PATH', 'default')}", flush=True)
print_log(rank, logger.info, f'pa_runner: {runner}')
runner.warm_up()
infer_params = {
    'inputs': infer_inputs,
    'batch_size': args.max_batch_size,
    'max_output_length': args.max_output_length,
    'ignore_eos': args.ignore_eos,
    'is_chat_model': args.is_chat_model,
}
repeat = int(os.getenv('BENCH_REPEAT', '5'))
for index in range(repeat):
    texts, token_counts, elapsed = runner.infer(**infer_params)
    if rank == 0:
        print(f'RESULT_E2E run={index + 1} seconds={elapsed:.6f} generated={token_counts[0]}', flush=True)
        print(f'RESULT_TEXT run={index + 1} {texts[0]}', flush=True)
