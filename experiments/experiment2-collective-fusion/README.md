# 实验 2 · 原生请求合批

在相同 Qwen 权重、TP=2 和输出长度下，对照两个等长请求逐条推理与原生 batch=2。使用双卡 Ascend 开发环境、ATB-Models 及其 examples/run_pa.py、torchrun 和本地 FP16 checkpoint。

## 运行与核验

从本实验目录执行：

请先按根 README 准备环境和 Python 依赖。[运行环境](../../README.md#运行环境)

```bash
export MODEL_DIR="${MODEL_DIR:-$PWD/../../models/Qwen2.5-7B-Instruct}"
ATB_PROFILING_ENABLE=1 bash run_qwen_batch_ab.sh
```

启用 profiler 的单次运行结束后，本轮 `analysis/experiment2-comparison.csv` 提供优化前后对照。同目录还有逐配置 CSV、逐样本 CSV 和 PNG。成功后写入 `analysis/COMPLETE`。

默认输出 16 个 token，执行 5 轮；可分别用 MAX_OUTPUT_LENGTH、BATCH_CONTROL_ROUNDS 调整。关闭采集时使用 ATB_PROFILING_ENABLE=0。脚本校验两条请求的生成文本和长度，失败时显示日志尾部。

结果目录含 `run.log` 和 `profiler/` 下各 rank 的原始逐请求 trace。每轮顺序为 separate、batch、batch、separate；separate 的两条单请求 trace 配成一个工作量，batch 使用一条 trace。脚本逐 rank 汇总 HCCL 调用、trace 事件累计时长与按元素 dtype 推导的逻辑载荷。事件时长可能重叠，不是物理链路流量或端到端墙钟时间。

## 最新五轮测量

2026-11-30 五轮运行中，每 rank 每对请求的 HCCL 调用中位数从 1,856 降至 928（−50%），逻辑载荷保持 25,115,648 B。各 arm 单独计算的事件时长中位数为 rank 0：522.405 → 32.266 ms，rank 1：713.239 → 991.809 ms。按 ABBA 配对逐对计算后再取中位百分比变化，rank 0 为 −78.4%（10 对中 9 对 batch 较低），rank 1 为 −19.0%（10 对中 6 对较低）。事件时间范围很宽，且 rank 1 两种汇总口径方向相反；这批样本是观察性证据，不能据此声称稳定或因果的通信时长下降。

同一运行的 `PARunner.infer` 两请求合计时间中位数为 separate 38.281 s、batch 18.909 s（−50.6%）；ABBA 配对的中位变化为 −50.9%，batch 在 10 对中均较快。这是请求推理时间，不是通信时间。五轮逐对 profiler 汇总和采集限制见[本轮报告](history/20261130T065028Z/run_summary.md)、[通信 CSV](history/20261130T065028Z/communication_summary.csv)与[请求时间 CSV](history/20261130T065028Z/request_timing.csv)；原始 trace 和完整 `run.log` 留在本机 `results/`，默认不随版本库分发。

较早的同日三轮运行单独保存在[三轮摘要](history/20261130T060238Z/run_summary.md)；2026-11-29 的历史运行保存在[历史逐轮表](history/20261129T141838Z/communication_summary.csv)。各轮单独分析，不跨运行合并均值。

同目录中的 benchmark_fusion.py 和 benchmark_int8_reduce.py 是集合通信微基准。请求合批主表使用 run_qwen_batch_ab.sh。Excel 中的“通信与计算融合”见 [FlashComm 实验](../flashcomm/README.md)。

原始结果、提取命令及绘图输出位置见[根目录运行说明](../../README.md)。
