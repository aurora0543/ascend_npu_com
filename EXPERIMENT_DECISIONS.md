# 实验去留表

判定环境：双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、Qwen2.5-7B FP16。结果区分模型路径与独立程序，不把代理实验记为模型优化。

| 实验 | 状态 | 当前结论 | 后续条件 |
|---|---|---|---|
| 1 前缀缓存 | ✅ 完成 | 模型 TTFT 中位数下降 29.8%，缓存命中 9/10 | 已完成 |
| 2 集合通信融合 | 🟡 部分完成 | 原生合批实测归约调用减半、payload 不变；自定义融合/INT8 未接入 Qwen | 取得受支持的图级融合或压缩入口后再评估 |
| 3 通信优先级 | ⏸ 未接入模型 | 独立顺序程序有结果；Qwen 没有可控 per-collective scheduler hook | 取得真实模型节点就绪事件及调度/stream 接口 |
| 4 算法选择 | ⏸ 未切换 | 本机合法配置对照均选中 RING，未形成算法 A/B | 仅在 profiler 确认算法标签变化时继续 |
| 5 小消息 collective | ✅ 基线完成 | HCCL Test 双卡正确；zero-copy 未能申请 DDR；参数筛查无稳定收益 | 可更换受支持的小消息优化路径 |
| 6 异步双缓冲 | ❌ 当前路径无收益 | Qwen async write 不降低 TP collective；代理 pipeline 慢约 4.5% | 找到可安全重叠的 Qwen 数据依赖后再开 |
| 7 分块 collective | ⚠️ 已测无收益 | 模型图含双归约节点，但 trace 调用和字节未增减；通信累计时间 +22.56%，TTFT +25.05% | 关闭当前分块开关；只有能建立有效计算/通信重叠时再探索 |
| 8 计算通信重叠 | ❌ 当前路径无收益 | Qwen FlashComm 增加字节并变慢，代理双流也变慢 | 发现真实独立计算段和节点 stream/event hook 后再开 |
| 9 rank 局部性 | ⏸ 映射受阻 | 当前逻辑设备到 PCI/NUMA 关系不唯一；近远对照未测 | 获取可复核的设备到 PCI/NUMA 映射后再做等核数交错对照 |
| 10 TP/PP/EP | 🟡 部分完成 | TP=2 模型可用且快于 TP=1；PP 初始化失败；稠密模型不适用 EP | 修复 PP 图或换合适模型后补布局比较 |
| 11 层切分 | ⏸ 受 PP 阻塞 | 无可运行 Qwen PP 基线，未测层切分 | PP 正确性通过后再测 |
| 12 HCCL buffer/protocol | ⏸ 目标 domain 受阻 | 64/128 配置未到 attention communicator；self-assigned domain 跳过 config 创建 | 为当前 communicator 路径提供受支持配置入口，并验证两个 rank 后再做交错性能测试 |

最新运行数字、关键日志及限制见[实验补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)和[实验总览](EXPERIMENTS.md)。
