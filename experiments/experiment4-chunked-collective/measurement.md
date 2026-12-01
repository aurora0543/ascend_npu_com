# 实验 4 · 分块通信测量记录

## 测试结果

使用 16 个生成 token 对照未分块和分块通信。当前仓库保存了 rank 0 的 profiler trace 摘要及两种配置的 token ID 校验记录。

| 指标（rank 0） | 未分块 | 分块 | 变化 |
|---|---:|---:|---:|
| 通信调用数 | 985 | 985 | 不变 |
| 逻辑通信载荷 | 662,229,504 B | 662,229,504 B | 不变 |
| HCCL 事件累计时间 | 922.215 ms | 1,130.221 ms | +22.56% |
| 首个 token 用时（TTFT） | 459.036 ms | 574.035 ms | +25.05% |

TTFT 增加 115 ms，通信事件累计时间增加 208.006 ms。调用次数和逻辑载荷没有下降，且首 token 和累计通信时间都变慢；这次测试未证明分块通信带来收益。分块造成的拆分/拼接开销与数据等待可能抵消预期收益。

## 采集口径与可复核材料

每种模式各运行一次，预热后采集一次长预填充及 16-token 生成；通信事件来自 rank 0 的 `torch_npu` ProfilerLevel0 trace。累计事件时长是 trace 中 HCCL 事件 duration 之和，事件可能重叠，不能解释为墙钟通信时间或物理链路字节。TTFT 使用该次请求的首 token 用时。调用数为该窗口的 collective 总数；分项包括 AllGather 32 次、AllGatherv 57 次、ReduceScatterv 56 次、AllReduce 840 次。

原始摘要与输出检查：[`recorded_trace_summary.txt`](results/recorded_trace_summary.txt)、[`recorded_generation_summary.txt`](results/recorded_generation_summary.txt)。两组 token ID 一致，均生成 16 个 token。单次运行只证明该配置被测过，不足以估计重复性或推广到其他模型、输入和硬件。

可复跑入口、构建方法及配置见本目录的[实验 4 README](README.md)。
