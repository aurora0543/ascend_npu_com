# Experiment 2 · 2026-11-30 five-round run

This is the metric summary for the local raw run `results/experiment2-collective-fusion-20261130T065028Z/`. The raw profiler trace and full log are local ignored artifacts. [communication_summary.csv](communication_summary.csv) preserves each rank's five ABBA rounds and both matched pairs per round; [request_timing.csv](request_timing.csv) preserves the corresponding two-request inference timings and output checks.

The run used `run_qwen_batch_ab.sh`, TP=2, output length 16, five ABBA rounds, and torch_npu profiler. All 20 turns completed, each produced the expected two 16-token outputs, and the script wrote `COMPLETE`. The trace parser found 30 request traces on each rank. The timing medians use 10 invocations per arm; each rank's communication medians use 10 matched two-request pairs per arm.

## Results

| Measure | Separate requests | Native batch | Change |
|---|---:|---:|---:|
| HCCL calls per rank, two-request workload (median) | 1,856 | 928 | −50.0% |
| Logical payload per rank, two-request workload | 25,115,648 B | 25,115,648 B | 0% |
| Rank 0 accumulated event duration (arm median) | 522.405 ms | 32.266 ms | paired median change −78.4%; lower in 9/10 pairs |
| Rank 1 accumulated event duration (arm median) | 713.239 ms | 991.809 ms | paired median change −19.0%; lower in 6/10 pairs |
| `PARunner.infer` duration for two requests (median) | 38.281 s | 18.909 s | −50.6% |

HCCL event durations varied greatly between pairs: Rank 0 ranged from 52.368–1,571.549 ms for separate requests and 27.239–1,575.874 ms for batch; Rank 1 ranged from 64.560–1,653.096 ms and 30.878–2,536.032 ms respectively. The paired median percentage is calculated per ABBA pair, then summarized; it differs from dividing the two independent arm medians because the samples are heavy-tailed. These data show lower event time in most pairs on rank 0 and a smaller majority on rank 1, but the wide ranges prevent a strong claim of stable or causal communication-time reduction. For inference time, the median paired change was −50.9%, with batch faster in all 10 pairs. The run confirms fewer calls and lower request inference time for this workload.

`event_ms` sums `dur` from request-scoped `hcom_*` trace events, converted from microseconds to milliseconds. Event durations may overlap; they are not wall-clock communication latency or physical link bytes. Logical payload is calculated from element count and dtype width.

Profiler logs warned that some memory records were incomplete and that profiling stopped while in RECORD state. HCCL traces were present in the expected count and parsed successfully; treat other profiler products as incomplete. Exact ATB build revision was not captured. Runtime versions reported in the configured environment were PyTorch 2.9.0+cpu and torch_npu 2.9.0.post4; CANN tooling was from the 9.0.1 installation path.
