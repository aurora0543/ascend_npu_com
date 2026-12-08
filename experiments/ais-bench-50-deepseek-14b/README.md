# DeepSeek-R1-Distill-Qwen-14B AIS-Bench data

The completed 25-round report is in [REPORT.md](REPORT.md), and the flat, one-row-per-round table is in [comparison.csv](comparison.csv). The trial manifest and archived run data are in `../ais-bench-50-config-ab/history/20261208T040550Z/`.

The tested checkpoint is ModelScope's `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`, converted from BF16 to FP16 for this Ascend 310P3/MindIE setup. The model files live under `models/` locally and are excluded from Git because of their size.

Each archived trial contains:

- `request_metrics.csv`: one row per request with success, output token count, TTFT, TPOT and SLO pass flags.
- `ais_bench_request_details.json`: AIS-Bench's detailed per-request fields, stored as parallel arrays under `requests`.
- `ais_bench_summary.json`: AIS-Bench run-level request counts, measured concurrency, duration, request rate and token throughputs.
- `mindie.json`, `treatment.json`, `run_metadata.txt`, memory records and service/benchmark logs for reproducing and interpreting the trial.

For example, read per-request details from the baseline like this:

```python
import json

path = "experiments/ais-bench-50-config-ab/history/20261208T040550Z/trials/001-baseline-start/ais_bench_request_details.json"
requests = json.load(open(path, encoding="utf-8"))["requests"]
for i in range(len(requests["id"])):
    print({
        "id": requests["id"][i],
        "success": requests["is_success"][i],
        "input_tokens": requests["input_tokens_len"][i],
        "output_tokens": requests["generate_tokens_len"][i],
        "prefill_latency_ms": requests["prefill_latency"][i],
        "sequence_latency_ms": requests["seq_latency"][i],
        "last_decode_latency_ms": requests["last_decode_latency"][i],
        "max_decode_token_latency_ms": requests["decode_max_token_latency"][i],
        "output_tokens_per_second": requests["generate_tokens_speed"][i],
        "queue_wait_time": requests["queue_wait_time"][i],
        "prefill_batch_size": requests["prefill_batch_size"][i],
        "decode_batch_size": requests["decode_batch_size"][i],
    })
```

`prefill_latency` is used as TTFT. TPOT is derived per request as `(seq_latency - prefill_latency) / (generate_tokens_len - 1)`. The detailed JSON also stores request IDs, start/end timestamps, input/output character counts, success/empty flags and batch metadata. Token-ID arrays are present but empty in this run, so generated token contents are not part of the archived metrics.

The full AIS-Bench output for the 25-round matrix also created `.h5` details and HTML charts under the local, ignored `results/ais-bench-50-longrun-20261208T040550Z/` directory. The detailed JSON and summary JSON are included in the archived, pushable history, so the metrics remain available without those larger files. The separate preliminary compatibility check artifacts are kept under `history/compatibility-baseline/` and `history/compatibility-baseline-retry/`; the successful retry contains a raw `.h5` file and charts as well. The first check used the old Qwen client model alias and was rejected by MindIE as “Model not found”; we corrected the alias before the successful retry and the full matrix. This preliminary failure was not a model-load or hardware compatibility failure.
