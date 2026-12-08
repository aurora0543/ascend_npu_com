"""AIS-Bench workload for 50 concurrent MindIE streaming requests."""
from ais_bench.benchmark.calculators import DefaultPerfMetricCalculator
from ais_bench.benchmark.clients import OpenAIChatStreamClient
from ais_bench.benchmark.datasets.custom import CustomDataset
from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.summarizers import DefaultPerfSummarizer

model_dir = "/workspace/communication_optimization/models/DeepSeek-R1-Distill-Qwen-14B-FP16"
data_path = "/workspace/communication_optimization/experiments/ais-bench-50-deepseek-14b/history/compatibility-baseline-retry/prompts.jsonl"
port = 1025
output_tokens = 128

models = [dict(
    attr="service", type=VLLMCustomAPIChatStream,
    abbr="mindie-deepseek_r1_distill_qwen_14b-tp2", path=model_dir, model="deepseek_r1_distill_qwen_14b",
    max_seq_len=2048, request_rate=0, retry=0,
    host_ip="127.0.0.1", host_port=port,
    max_out_len=output_tokens, batch_size=50, trust_remote_code=False,
    custom_client=dict(type=OpenAIChatStreamClient),
    generation_kwargs=dict(temperature=0.0, top_p=1.0, seed=1234),
)]

datasets = [dict(
    abbr="fixed-50-stream-requests", type=CustomDataset, path=data_path,
    reader_cfg=dict(input_columns=["question"], output_column=None),
    infer_cfg=dict(
        prompt_template=dict(type=PromptTemplate, template="{question}"),
        retriever=dict(type=ZeroRetriever),
        inferencer=dict(type=GenInferencer),
    ),
    eval_cfg=dict(),
)]

summarizer = dict(
    type=DefaultPerfSummarizer,
    calculator=dict(type=DefaultPerfMetricCalculator,
                    stats_list=["Average", "Median", "P95"]),
)
