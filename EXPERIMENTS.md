# 实验 1–12 进度

环境基线：双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、Qwen2.5-7B-Instruct FP16。带“模型”表示在 Qwen runner/模型图实测；“独立程序”表示 HCCL 测试或控制程序，不能外推为模型优化。

状态色：🟢 可用；🟡 未完成但有明确推进路线；⚪ 暂无进展，保留待条件成熟；🔴 当前方案无收益或阻塞严重，不继续投入。

| 实验 | 当前进度 | 类型与结果 |
|---|---|---|
| 1 前缀缓存 | 🟢 可用 | **模型。** MindIE prefix cache 命中 9/10 请求；TTFT 中位数 138.838→97.472 ms（-29.8%）。详见 [实验 1](experiment1-prefix-cache/README.md)。 |
| 2 集合通信融合 | 🟡 可推进 | **模型。** 原生合批使两请求的 AllReduce 调用从 1,792 降至 896，AllGather 从 64 降至 32，payload 不变；自定义融合/INT8 尚未接入。详见[实验 2](experiment2-collective-fusion/README.md)和[补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)。 |
| 3 通信优先级 | 🟡 可推进 | **独立程序已验证，模型未接入。** 源码含 stream/event 调度点，仍可沿 decoder 节点顺序做模型级验证；当前 LCOC 对照无稳定收益。详见[实验 3](experiment3-communication-priority/README.md)。 |
| 4 算法选择 | 🔴 当前不继续 | **独立 HCCL/Qwen 参数核查。** `HCCL_ALGO` 两种配置在本机均报告 RING，当前双卡路径未形成有效算法切换。详见[实验 4](experiment4-collective-algorithm/README.md)。 |
| 5 小消息通信 | 🟢 可用基线 | **独立程序。** CANN HCCL Test 双卡正确性通过；zero-copy 因 DDR 预留条件失败。详见[实验 5](experiment5-small-message-collectives/README.md)。 |
| 6 异步双缓冲 | 🔴 当前不继续 | **模型与独立程序。** Qwen `ASYNC_WRITE` 不降低 TP collective；代理 pipeline 慢约 4.5%。详见[实验 6](experiment6-async-double-buffer/README.md)。 |
| 7 分块 collective | 🔴 当前不继续 | **模型。** 双归约图未使 trace 调用数翻倍或减少 payload；累计 HCCL 事件时间 +22.56%，交错 TTFT +25.05%。详见[实验 7](experiment7-chunked-collectives/README.md)及[补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)。 |
| 8 计算通信重叠 | 🔴 当前不继续 | **模型与独立程序。** FlashComm 增加通信量并变慢；合成双流代理也慢约 4.5%。详见[实验 8](experiment8-compute-communication-overlap/README.md)。 |
| 9 rank 局部性 | 🔴 当前主机不继续 | **拓扑核查及模型启动器冒烟。** 设备到 PCI/NUMA 映射不唯一，无法构造有效近远对照。详见[实验 9](experiment9-rank-locality/README.md)。 |
| 10 并行策略 | 🟢 TP=2 可用 | **模型。** Qwen TP=2 比 TP=1 快；PP=2 图初始化失败，稠密 Qwen 不适用 EP。详见[实验 10](experiment10-parallel-strategy/README.md)。 |
| 11 层切分 | ⚪ 暂缓保留 | **模型未完成。** PP 图初始化失败，目前没有可比较的层切分数据；待 PP 图可运行或换用适合的模型后重评。详见[实验 11](experiment11-layer-partitioning/README.md)。 |
| 12 HCCL buffer/protocol | 🔴 当前路径不继续 | **模型。** 64/128 配置未进入目标 communicator 创建分支，且当前初始化路径无受支持的透传入口。详见[实验 12](experiment12-hccl-buffer-protocol/README.md)及[补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)。 |

## 结果与复现入口

- [实验去留表](EXPERIMENT_DECISIONS.md)：是否继续及当前阻塞条件。
- [实验补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)：实验 2、3、7、9、12 的最新数据和证据。
- [ATB 源码改动与构建步骤](ATB_SOURCE_EXPERIMENTS.md)、[服务器交接记录](SERVER_HANDOFF.md)：固定版本、补丁与上机运行说明。
- [实验记录与历史基线](EXPERIMENT_NOTES.md)：环境信息及早期实验口径。
