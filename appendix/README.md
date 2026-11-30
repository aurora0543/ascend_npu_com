# Appendix

[返回主 README](../README.md)

## 补充测试与观察

| 方法 | 记录与判定 |
|---|---|
| ASYNC_WRITE | AllReduce 均为 224 次，AllGather 均为 8 次。HCCS 数据量从 4.658 增至 4.665 MB。 |
| [FlashComm](../experiments/flashcomm/README.md) | 长预填充单次 rank 1 trace 中，事件时间从 160.912 降至 63.471 ms，调用数从 232 增至 289，HCCS 数据量从 649.818 增至 655.545 MB，端到端从 8.962 增至 9.787 s。 |
| 小消息零拷贝 | DDR 预留失败，通信未启动。 |
| 集合通信算法、HCCL buffer | 算法两组均走 Ring；buffer 两组均走自分配通信域，配置均未形成不同执行路径。 |
| rank 拓扑放置 | 两个逻辑设备报告相同 PCI 地址，无法区分近端和远端。 |
| PP、EP 与层切分 | 初始化、设备数量及 EP 内存条件受限；层切分缺少可运行的 PP 基线。 |

本节保留此前的摘要记录；对应的补充原始日志不在当前工作副本中。该表用于说明测试结论和限制，不作为可重复性数据集。

## 补充测试入口

- [小消息集合通信](../supplementary-small-message-collectives/README.md)
- [并行策略基线](../supplementary-parallel-strategy/README.md)
