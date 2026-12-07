"""AIS-Bench performance config for 34 concurrent OpenAI-compatible requests."""
from ais_bench.benchmark.clients import OpenAIChatStreamClient
from ais_bench.benchmark.datasets.custom import CustomDataset
from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.summarizers import DefaultPerfSummarizer
from ais_bench.benchmark.calculators import DefaultPerfMetricCalculator

model_dir = "__MODEL_DIR__"
data_path = "__DATA_PATH__"
host = "127.0.0.1"
port = __PORT__
concurrency = __CONCURRENCY__
output_tokens = __OUTPUT_TOKENS__

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr="mindie-qwen25-7b-stream",
        path=model_dir,
        model="qwen25_7b",
        max_seq_len=2048,
        request_rate=0,
        retry=0,
        host_ip=host,
        host_port=port,
        max_out_len=output_tokens,
        batch_size=concurrency,
        trust_remote_code=False,
        custom_client=dict(type=OpenAIChatStreamClient),
        generation_kwargs=dict(temperature=0.0, top_p=1.0, seed=1234),
    )
]

datasets = [
    dict(
        abbr="ais-bench-34-fixed-prompts",
        type=CustomDataset,
        path=data_path,
        reader_cfg=dict(input_columns=["question"], output_column=None),
        infer_cfg=dict(
            prompt_template=dict(type=PromptTemplate, template="{question}"),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(type=GenInferencer),
        ),
        eval_cfg=dict(),
    )
]

summarizer = dict(
    type=DefaultPerfSummarizer,
    calculator=dict(
        type=DefaultPerfMetricCalculator,
        stats_list=["Average", "Min", "Max", "Median", "P75", "P90", "P95", "P99"],
    ),
)
