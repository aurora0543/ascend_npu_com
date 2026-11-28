# 实验 7：分块张量并行通信

## 目标

把大消息 collective 拆成较小数据块，让较早的数据块与可用计算重叠，减少尾部等待。

## 初步实现方案

需要修改 ATB-Models 模型图和安全切分点。根据真实 TP 激活形状扫描块大小，同时考虑额外启动次数、临时空间和对齐要求；不要直接使用未经测量的固定块大小。

## 首轮实验

对一个真实 TP 激活扫多个块大小，记录总通信时间、暴露通信等待、操作启动次数、内存开销与正确性，再用固定推理负载验证 TTFT/TPOT。

## 本机可行性与当前状态

本机有 Qwen2.5-7B FP16 和 TP=2 HCCL 通信，但 ATB-Models/MindIE 没有 Qwen collective 分块开关。Qwen request-level profile 可读到 HCCL 消息尺寸；C++ graph 无可用的单 collective chunk-size 插口。合成双 rank 分块 A/B 已跑通并显示额外启动使通信变慢，因此停止纯分块实现。

## 双卡分块微基准（2026-11-28）

新增 [`benchmark_chunking.py`](benchmark_chunking.py)，固定 TP=2 HCCL、每 rank 2 MiB FP16 payload（1,048,576 elements），对每次迭代的输入重置后执行 AllReduce，并检查两 rank 结果均为 3。3 次预热、10 次计时，报告两 rank 每迭代耗时的中位数：

| 每块 FP16 elements | 调用数 | 中位数 | P95 | 校验 |
|---:|---:|---:|---:|---|
| 1,048,576（不分块） | 1 | 0.660 ms | 0.722 ms | 通过 |
| 524,288 | 2 | 0.813 ms | 0.879 ms | 通过 |
| 262,144 | 4 | 1.336 ms | 1.503 ms | 通过 |
| 131,072 | 8 | 2.201 ms | 2.304 ms | 通过 |

这验证本机双卡 HCCL 正确性，也显示在没有计算重叠时拆成多次 collective 会因额外启动而更慢。该合成微基准不是 Qwen 图级结果，且未做 profiler 字节校验；不能外推到带有效 overlap 的 chunking。后续若无安全的并行计算区间，停止纯分块方案。

Qwen TP=2 profile 中 HCCS collective 有 7.168 KiB 和 50.176 KiB 两种主要消息。当前 ATB C++ `qwen_QwenDecoderModel` 路径没有可配置的单个 AllReduce chunk-size 接口；在没有可重编译的 Qwen graph operator 与可重叠计算段时，不把纯切块接入模型。

## 判定标准

区分总通信量与暴露等待时间。分块若只增加调用次数、没有增加计算通信重叠，就不能算有效。
