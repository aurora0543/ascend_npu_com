# 实验 1–12 进度

环境基线：双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、Qwen2.5-7B-Instruct FP16。带“模型”表示在 Qwen runner/模型图实测；“独立程序”表示 HCCL 测试或控制程序，不能外推为模型优化。

状态色：🟢 可用；🟡 未完成但有明确推进路线；⚪ 暂无进展，保留待条件成熟；🔴 当前方案无收益或阻塞严重，不继续投入。

| 实验 | 当前进度 | 类型与结果 |
|---|---|---|
| 1 前缀缓存 | 🟢 可用 | **模型。** MindIE prefix cache 命中 9/10 请求；TTFT 中位数 138.838→97.472 ms（-29.8%）。详见 [实验 1](experiment1-prefix-cache/README.md)。 |
| 2 集合通信融合 | 🟡 可推进 | **模型。** 原生合批使 AllReduce 调用减半、payload 不变；关闭 profiler 的两请求完成时延中位数 1.546→0.777 s（-49.7%，每组 6 次）。自定义融合/INT8 尚未接入。详见[实验 2](experiment2-collective-fusion/README.md)。 |
| 3 通信优先级 | 🔴 停止 | **模型。** Qwen DAP paired-prefill 真实 trace 中归约调用翻倍、payload 不变，AllReduce 累计时间和请求时延均变差。见[红色实验说明](RED_EXPERIMENTS.md)及[trace 摘录](evidence/20261129/experiment3-dap-profile.txt)。 |
| 4 算法选择 | 🔴 停止 | **独立 HCCL/Qwen 参数核查。** 配置对照均选中 RING，未形成有效算法切换。见[红色实验说明](RED_EXPERIMENTS.md)。 |
| 5 小消息通信 | 🟢 可用基线 | **独立程序。** CANN HCCL Test 双卡正确性通过；zero-copy 因 DDR 预留条件失败。详见[实验 5](experiment5-small-message-collectives/README.md)。 |
| 6 异步双缓冲 | 🔴 停止 | **模型与独立程序。** Qwen `ASYNC_WRITE` 不降低 TP collective；代理 pipeline 慢约 4.5%。见[红色实验说明](RED_EXPERIMENTS.md)。 |
| 7 分块 collective | 🔴 停止 | **模型。** 双归约图未使 trace 调用数翻倍或减少 payload；累计 HCCL 事件时间 +22.56%，交错 TTFT +25.05%。见[红色实验说明](RED_EXPERIMENTS.md)及 [trace 摘录](evidence/20261129/experiment7-collectives.txt)。 |
| 8 计算通信重叠 | 🔴 停止 | **模型与独立程序。** FlashComm 增加通信量并变慢；合成双流代理也慢约 4.5%。见[红色实验说明](RED_EXPERIMENTS.md)。 |
| 9 rank 局部性 | 🔴 当前主机停止 | **拓扑核查及模型启动器冒烟。** 设备到 PCI/NUMA 映射不唯一，无法构造有效近远对照。见[红色实验说明](RED_EXPERIMENTS.md)。 |
| 10 并行策略 | 🟢 TP=2 可用 | **模型。** Qwen TP=2 比 TP=1 快；PP=2 图初始化失败，稠密 Qwen 不适用 EP。详见[实验 10](experiment10-parallel-strategy/README.md)。 |
| 11 层切分 | ⚪ 暂缓保留 | **模型未完成。** PP 图初始化失败，目前没有可比较的层切分数据；待 PP 图可运行或换用适合的模型后重评。详见[实验 11](experiment11-layer-partitioning/README.md)。 |
| 12 HCCL buffer/protocol | 🔴 当前路径停止 | **模型。** 64/128 配置未进入目标 communicator 创建分支；当前初始化路径无受支持的透传入口。见[红色实验说明](RED_EXPERIMENTS.md)及[domain 日志](evidence/20261129/experiment12-domain.txt)。 |

## 结果与复现入口

- [实验去留表](EXPERIMENT_DECISIONS.md)：是否继续及当前阻塞条件。
- [红色实验说明](RED_EXPERIMENTS.md)：实验 3、4、6、7、8、9、12 的停止原因与重开条件。
- [实验记录与历史基线](EXPERIMENT_NOTES.md)：环境信息及早期实验口径。
