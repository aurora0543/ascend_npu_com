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

## Qwen 图级复测（2026-11-29）

固定提交分支的补丁加入 `QWEN_TP_CHUNK2`，在满足 TP=2 FP16 prefill 条件时建成 `Split → AllReduce ×2 → Concat`。新增 [`run_profiled_request.py`](run_profiled_request.py) 在 warm-up 后只 profile 目标请求，并打印实际生成 token ID。两 rank 都出现建图日志，原始/分块输出 16 个 token ID 完全一致。

rank 0 trace 中，`hcom_allReduce` 都为 840 次、每次 3,584 个 FP16 元素（7,168 B）；大消息 `reduceScatterv`/`allGatherv` 分别为 56/57 次，每次 2,867,200 个 FP16 元素（5,734,400 B），A/B 调用数及尺寸不变。HCCL 事件累计时间 922.216→1,130.220 ms，trace event payload 两边均为 662,229,504 B。Profiler 关闭后，单 token 请求交错各 3 次，TTFT 中位数 459.036→574.035 ms（+25.05%）。因此图构造确实有两个归约节点，但设备 trace 未显示归约调用数翻倍或总通信量变化；本负载下推理更慢。细节见[补测汇总](../EXPERIMENT_FOLLOWUP_20261129.md)与 [`evidence/20261129`](../evidence/20261129/)；原始 trace 留在服务器 ignored results 目录。

## 判定标准

区分总通信量与暴露等待时间。分块若只增加调用次数、没有增加计算通信重叠，就不能算有效。
