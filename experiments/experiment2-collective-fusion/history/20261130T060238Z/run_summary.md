# Experiment 2 · 2026-11-30 run summary

This is a metric summary of the local raw run `results/experiment2-collective-fusion-20261130T060238Z/`. The raw profiler trace and full run log are generated, ignored artifacts; they are not included in the repository. [communication_summary.csv](communication_summary.csv) keeps the rank/round/pair communication measurements; [request_timing.csv](request_timing.csv) records the paired inference timings and output checks.

The run used the repository's `run_qwen_batch_ab.sh`, TP=2, output length 16, three ABBA rounds, and torch_npu profiler. The `BATCH_CONTROL` records report the two-request inference duration returned by `PARunner.infer`. Medians across six invocations were 37.980 s for separate requests and 19.708 s for native batch (−48.1%). This is inference time, not communication time.

Each request-scoped trace was parsed for `hcom_*` events. `event_ms` is the sum of trace event `dur` values converted from microseconds to milliseconds. Logical payload is `count × dtype width`; it is not physical network traffic. Matched pairs are ordered as separate→batch and batch→separate within each ABBA round.

| Measure | Separate | Native batch | Change |
|---|---:|---:|---:|
| HCCL calls per rank, two requests (median) | 1,856 | 928 | −50.0% |
| Logical payload per rank, two requests | 25,115,648 B | 25,115,648 B | 0% |
| Rank 0 accumulated event duration (arm median) | 175.148 ms | 277.472 ms | paired median change −32.5%; lower in 3/6 pairs |
| Rank 1 accumulated event duration (arm median) | 569.313 ms | 566.917 ms | paired median change −63.7%; lower in 4/6 pairs |

Event-time ranges across the six paired samples per arm were: rank 0 separate 54.160–1,320.874 ms, batch 25.689–1,118.373 ms; rank 1 separate 61.534–1,853.853 ms, batch 34.428–2,082.570 ms. Paired changes differ from ratios of the independent arm medians because the event-time distribution has large outliers. This three-round run is too variable to establish a stable event-time reduction. It does support fewer HCCL calls and lower inference duration for this workload. Rank event durations can overlap; neither their sum nor an individual rank's sum is wall-clock communication latency.

The captured run log did not record exact software build versions, full host metadata, or an environment manifest. Treat this as an observed run, not a fully environment-pinned benchmark. The per-pair summary is in [communication_summary.csv](communication_summary.csv); the earlier run is in [20261129T141838Z](../20261129T141838Z/communication_summary.csv).
