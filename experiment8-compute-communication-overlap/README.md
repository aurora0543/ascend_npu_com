# 实验 8：计算与通信重叠

## 目标

把可独立执行的计算安排在通信提交和等待之间，以隐藏通信时延。

## 初步实现方案

需要调整 ATB 执行图或模型层调度，必要时使用不同 stream 和显式 event。先为一个 transformer block 画出依赖图，只把真正独立的计算放入通信间隔。

## 首轮实验

用 profiler 统计重叠比例、暴露通信等待和端到端时间，并检查输出数值一致性。端到端 TTFT/TPOT 作为辅助指标；通信开销下降应以通信时间线为证据。

## 本机可行性与当前状态

ATB-Models 暴露 stream/event 接口，Qwen TP=2 request-level profile 已取得。现有 FlashComm Qwen overlap 图 A/B 没有减少通信，profile E2E 还更慢；合成 stream overlap 也慢约4.5%。安装栈没有 per-node stream/event hook，本实验按无收益停止。

## 双流代理验证（2026-11-28）

[`benchmark_overlap.py`](benchmark_overlap.py) 在 TP=2 HCCL 上执行 4 个等长 256 KiB AllReduce，并穿插独立的 512×512 NPU matmul。串行与 async stream pipeline 都保持相同 collective 次数/字节，并校验 Reduce 输出和 matmul 输出。2 次预热、5 次计时：串行中位数 1.762 ms，pipeline 1.841 ms（+4.5%）。该简单代理没有显示收益，且没有证明 Qwen 的独立计算依赖；异步 stream 的工作不能视为实验成功。实验6可复用该结果作为“需要存在有效流水依赖”的负向筛查，当前不进入 Qwen 图级实现。

统一代理入口：`tools/run_proxy_experiments.py --only 2,7,8 --dry-run` 可列出命令；去掉 `--dry-run` 后依次运行双卡 HCCL 代理并把日志写入 `results/<UTC>_proxies/`。

Qwen 长 prefill 请求级 A/B 进一步测了 ATB FlashComm 图路径：HCCS payload +0.88%，profile E2E 8.962→9.787 s，输出 token 一致，没有通信收益。当前 Qwen Python 层没有 per-node stream/event 调度接口；异步代理和模型图候选都未显示下降，本实验以无收益停止。对照见[Qwen A/B结果](../experiment2-collective-fusion/results/qwen_tp2_ab_20261128.md)。

## 判定标准

时间线上需要出现实际的计算/通信重叠，并减少暴露等待。只缩短请求时间不能单独证明通信被隐藏。
