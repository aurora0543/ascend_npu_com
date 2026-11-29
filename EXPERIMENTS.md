# 实验 1–12 进度

环境基线：双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、Qwen2.5-7B-Instruct FP16。带“模型”表示在 Qwen runner/模型图实测；“独立程序”表示 HCCL 测试或控制程序，不能外推为模型优化。

| 实验 | 当前进度 | 类型与结果 |
|---|---|---|
| 1 前缀缓存 | 完成，模型有收益 | **模型。** MindIE prefix cache 命中 9/10 请求；TTFT 中位数 138.838→97.472 ms（-29.8%）。详见 [实验 1](experiment1-prefix-cache/README.md)。 |
| 2 集合通信融合 | 部分完成，自定义融合未接入 | **模型。** 原生合批使两请求的 AllReduce 调用从 1,792 降至 896，AllGather 从 64 降至 32，payload 不变；FlashComm Qwen 路径 payload +0.88%。INT8/打包只验证独立程序。详见[实验 2](experiment2-collective-fusion/README.md)和[补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)。 |
| 3 通信优先级 | 未接入 Qwen | **独立程序。** FIFO/critical-first 提交顺序可测，critical-first 读回更早；没有 Qwen scheduler/stream hook。Qwen LCOC 对照未显示稳定收益。详见[实验 3](experiment3-communication-priority/README.md)。 |
| 4 算法选择 | 未确认切换算法 | **独立 HCCL/Qwen 参数核查。** `HCCL_ALGO` 两种配置在本机均报告 RING，未形成有效 Ring/Pipeline 对照。详见[实验 4](experiment4-collective-algorithm/README.md)。 |
| 5 小消息通信 | 基线完成，后续参数无稳定收益 | **独立程序。** CANN HCCL Test 双卡正确性通过；zero-copy 因 DDR 预留条件失败。Qwen 运行时配置筛查未发现稳定通信收益。详见[实验 5](experiment5-small-message-collectives/README.md)。 |
| 6 异步双缓冲 | 当前路径无通信收益 | **模型与独立程序。** Qwen `ASYNC_WRITE` 不降低 TP collective；代理 pipeline 慢约 4.5%。详见[实验 6](experiment6-async-double-buffer/README.md)。 |
| 7 分块 collective | 模型图接入并完成 profile；无收益 | **模型。** 构图含两个 AllReduce 节点，但 trace 调用数未翻倍、总 payload 不变；profile 累计 HCCL 事件时间 +22.56%，无 profiler 交错 TTFT 中位数 +25.05%。输出 token ID 一致。详见[实验 7](experiment7-chunked-collectives/README.md)及[补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)。 |
| 8 计算通信重叠 | 当前路径无收益 | **模型与独立程序。** FlashComm Qwen 路径增加通信量并变慢；合成双流代理也慢约 4.5%。详见[实验 8](experiment8-compute-communication-overlap/README.md)。 |
| 9 rank 局部性 | 近端/远端对照受阻 | **拓扑核查及模型启动器冒烟。** 当前 npu-smi 不能唯一映射逻辑设备到 PCI/NUMA，故未做等核数近远对照。详见[实验 9](experiment9-rank-locality/README.md)。 |
| 10 并行策略 | 部分完成 | **模型。** Qwen TP=2 比 TP=1 快；PP=2 图初始化失败，稠密 Qwen 不适用 EP。详见[实验 10](experiment10-parallel-strategy/README.md)。 |
| 11 层切分 | 受 PP 阻塞 | **模型未完成。** 当前 Qwen PP 图初始化失败，未有可比较的层切分结果。详见[实验 11](experiment11-layer-partitioning/README.md)。 |
| 12 HCCL buffer/protocol | 目标 communicator 参数透传受阻 | **模型。** 64/128 配置到达 `CommInfo`，但 attention domain=2 走 self-assigned 路径，未调用 `HcclCreateSubCommConfig`；生效后的性能对照未测。详见[实验 12](experiment12-hccl-buffer-protocol/README.md)及[补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)。 |

## 结果与复现入口

- [实验去留表](EXPERIMENT_DECISIONS.md)：是否继续及当前阻塞条件。
- [实验补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)：实验 2、3、7、9、12 的最新数据和证据。
- [ATB 源码改动与构建步骤](ATB_SOURCE_EXPERIMENTS.md)、[服务器交接记录](SERVER_HANDOFF.md)：固定版本、补丁与上机运行说明。
- [实验记录与历史基线](EXPERIMENT_NOTES.md)：环境信息及早期实验口径。
