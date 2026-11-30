# 实验 2 · 原生请求合批

在相同 Qwen 权重、TP=2 和输出长度下，对照两个等长请求逐条推理与原生 batch=2。使用双卡 Ascend 开发环境、ATB-Models 及其 examples/run_pa.py、torchrun 和本地 FP16 checkpoint。

## 运行与核验

从本实验目录执行：

```bash
export MODEL_DIR="$PWD/../../models/Qwen2.5-7B-Instruct-FP16"
ATB_PROFILING_ENABLE=1 bash run_qwen_batch_ab.sh
```

默认输出 16 个 token，执行 3 轮；可分别用 MAX_OUTPUT_LENGTH、BATCH_CONTROL_ROUNDS 调整。关闭采集时使用 ATB_PROFILING_ENABLE=0。脚本校验两条请求的生成文本和长度，失败时显示日志尾部。

结果目录含 run.log 和 profiler/ 下各 rank 的原始 trace。每个 rank 每轮的 6 条 trace 依序对应逐条的两个请求、两次原生 batch、再逐条的两个请求。比较相同工作量时，逐条组按相邻两个请求求和，batch 组取一次推理；各 rank 单独比较。历史每 rank 的调用数从 1,856 降至 928，逻辑载荷均为 25,115,648 B。[历史配对表](history/20261129T141838Z/communication_summary.csv)

同目录中的 benchmark_fusion.py、benchmark_int8_reduce.py 和 run_qwen_flashcomm.py 是其他测试入口。本实验主表使用 run_qwen_batch_ab.sh。

原始结果、提取命令及绘图输出位置见[根目录运行说明](../../README.md)。
