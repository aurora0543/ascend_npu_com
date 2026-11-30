# Prefix-cache A/B analysis

Run: `20261128T110929Z`, 2 × 310P3, MindIE 3.1.0, CANN 9.0.1, Qwen2.5-7B FP16. Each arm sent one readiness request, one separate warmup, then 10 measured requests with a 256-word shared prefix and distinct suffixes; output length was 16 tokens.

## Client results

| Metric | Baseline median | Prefix-cache median | Change |
|---|---:|---:|---:|
| TTFT | 138.838 ms | 97.472 ms | -29.8% |
| TPOT proxy | 53.028 ms | 53.265 ms | +0.4% |
| Total elapsed | 932.386 ms | 895.118 ms | -4.0% |

## Cache evidence

The prefix-cache service reported one measured request with 0 cached tokens, followed by 9 requests each with 256 local cached tokens out of 299 input tokens (85.619% per request; final request 256/300, 85.333%).

## HCCL report

The report is from the valid device/rank 1 `hccl_single_device.db` in each msprof collection. `total_time` is the accumulated collective event duration converted from nanoseconds to milliseconds. It covers service startup/warmup, readiness probe, benchmark warmup and measured requests, not only the measured requests. The four event duration totals are not wall-clock critical-path time and can overlap.

| Collective | Baseline count | Prefix-cache count | Baseline total | Prefix-cache total | Time change |
|---|---:|---:|---:|---:|---:|
| AllReduce | 8,169 | 8,320 | 2,780.039 ms | 1,973.172 ms | -29.0% |
| AllGather | 298 | 303 | 92.380 ms | 224.829 ms | +143.4% |
| AllGatherv | 228 | 228 | 209.815 ms | 213.081 ms | +1.6% |
| ReduceScatterV | 224 | 224 | 190.253 ms | 193.569 ms | +1.7% |
| Sum of these event durations | 8,919 | 9,075 | 3,272.487 ms | 2,604.650 ms | -20.4% |

Interpretation: cache hits are confirmed. AllReduce invocation count did not fall; its accumulated event duration fell by 29%. AllGather duration increased substantially, so the run supports a reduction in AllReduce time but not a claim that every communication type improved. Profiling includes warmup and service startup, so a future iteration should add request-scoped profiler markers or isolate only measured iterations.
