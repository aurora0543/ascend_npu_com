# 实验去留表

判定环境：双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、Qwen2.5-7B FP16。结果区分模型路径与独立程序，不把代理实验记为模型优化。

状态色：🟢 可用；🟡 未完成但有明确推进路线；⚪ 暂无进展，保留待条件成熟；🔴 当前方案无收益或阻塞严重，不继续投入。

| 实验 | 状态 | 当前结论 | 后续条件 |
|---|---|---|---|
| 1 前缀缓存 | 🟢 可用 | 模型 TTFT 中位数下降 29.8%，缓存命中 9/10 | 已完成 |
| 2 集合通信融合 | 🟡 可推进 | 原生合批实测归约调用减半、payload 不变；关闭 profiler 的两请求完成时延 6 次/组中位数下降 49.7%；自定义融合/INT8 未接入 Qwen | 扩大交错样本并分离通信启动收益与计算合批收益 |
| 3 通信优先级 | 🔴 停止 | Qwen DAP paired-prefill 将归约调用翻倍，payload 不变且通信/请求时延更差 | 新调度能隐藏 HCCL 等待或减少启动次数后再重开 |
| 4 算法选择 | 🔴 当前不继续 | 配置对照均选中 RING，当前双卡路径无法形成有效算法 A/B | 除非 profiler 显示实际算法可切换 |
| 5 小消息 collective | 🟢 可用基线 | HCCL Test 双卡正确；zero-copy 未能申请 DDR | 可直接复用基线 |
| 6 异步双缓冲 | 🔴 当前不继续 | Qwen async write 不降低 TP collective；代理 pipeline 慢约 4.5% | 当前模型路径不继续 |
| 7 分块 collective | 🔴 当前不继续 | 图含双归约节点，但 trace 调用和字节未增减；通信累计时间 +22.56%，TTFT +25.05% | 停止当前纯分块路径 |
| 8 计算通信重叠 | 🔴 当前不继续 | Qwen FlashComm 增加字节并变慢，代理双流也变慢 | 当前路径不继续 |
| 9 rank 局部性 | 🔴 当前主机不继续 | 设备到 PCI/NUMA 映射不唯一，且没有有效近远对照 | 需更换可识别设备映射的主机/拓扑 |
| 10 TP/PP/EP | 🟢 TP=2 可用 | TP=2 模型快于 TP=1；PP 初始化失败；稠密模型不适用 EP | 复用 TP=2；PP/EP 按前置条件另评 |
| 11 层切分 | ⚪ 暂缓保留 | 无可运行 Qwen PP 基线，未测层切分 | PP 图可运行或更换模型后重评 |
| 12 HCCL buffer/protocol | 🔴 当前路径不继续 | 64/128 未到目标 communicator；self-assigned domain 跳过配置式创建 | 当前 MindIE 路径不投入后续性能测试 |

红色项目的停止原因见[红色实验说明](RED_EXPERIMENTS.md)；当前可推进的模型级通信计数收益见[实验 2](experiment2-collective-fusion/README.md)和[实验总览](EXPERIMENTS.md)。
