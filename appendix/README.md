# Appendix

[返回主 README](../README.md)

## 补充测试与观察

| 方法 | 记录与判定 |
|---|---|
| [实验 6：异步写入与双缓冲](../experiments/experiment6-async-write-double-buffer/README.md) | ASYNC_WRITE 开关对照中，AllReduce 均为 224 次、AllGather 均为 8 次，HCCS 数据量 4.658 → 4.665 MB；单独双缓冲对照耗时增加约 4.5%，未观察到可用收益。 |
| [实验 4：分块通信](../experiments/experiment4-chunked-collective/README.md) | 16-token 对照中通信 985 次、逻辑载荷 662,229,504 B 均不变；累计通信事件时间 922.215 → 1,130.221 ms（+22.56%），TTFT 459.036 → 574.035 ms（+25.05%）。 |
| [FlashComm](../experiments/flashcomm/README.md) | 长预填充单次 rank 1 trace 中，事件时间从 160.912 降至 63.471 ms，调用数从 232 增至 289，HCCS 数据量从 649.818 增至 655.545 MB，端到端从 8.962 增至 9.787 s。 |
| 小消息零拷贝 | DDR 预留失败，通信未启动。 |
| 集合通信算法、HCCL buffer | 算法两组均走 Ring；buffer 两组均走自分配通信域，配置均未形成不同执行路径。 |
| rank 拓扑放置 | 两个逻辑设备报告相同 PCI 地址，无法区分近端和远端。 |
| PP、EP 与层切分 | 初始化、设备数量及 EP 内存条件受限；层切分缺少可运行的 PP 基线。 |

实验记录和原始证据按实验编号归档在 `experiments/`；本附录仅提供补充实验索引及测试边界。实验 6 按现存历史结果记录，实验 4 保存了 rank 0 trace 摘要及生成 token 校验。

## 补充测试入口

- [小消息集合通信](../supplementary-small-message-collectives/README.md)
- [并行策略基线](../supplementary-parallel-strategy/README.md)
