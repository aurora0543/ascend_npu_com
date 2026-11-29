# 2026-11-29 实验补测

## 汇总

| 实验 | 实际改动（模型/独立程序） | 对照值 | 改动后数值 | 结论 | 证据文件 |
|---|---|---|---|---|---|
| 7 分块 collective（Qwen2.5-7B TP=2） | 使用 `QWEN_TP_CHUNK2=1` 构造 Split → 2×AllReduce → Concat；warm-up 后以 torch_npu profiler 记录同一 rank 的一次完整 1,600 词 prefill/decode 请求；另以 profiler 关闭、同一输入、单输出 token 交错各测 3 次 | 原始图：trace `hcom_allReduce` 840 次×7,168 B；大消息 `reduceScatterv` 56 次、`allGatherv` 57 次，二者每次 5,734,400 B；全部 HCCL trace 事件累计 922.216 ms、payload 662,229,504 B；TTFT 中位数 459.036 ms | 分块图：trace `hcom_allReduce` 仍为 840 次×7,168 B；大消息仍为 56/57 次、尺寸未减半；事件累计 1,130.220 ms（+22.56%），payload 仍为 662,229,504 B；TTFT 中位数 574.035 ms（+114.999 ms，+25.05%）；16 个生成 token ID 完全相同 | 图构造层出现两个 AllReduce 节点，但 profiler 中归约调用没有变成两倍；通信总量不变，累计通信事件时间增加，首 token 推理变慢。未观察到有效 overlap | [trace 指标](evidence/20261129/experiment7-collectives.txt)、[token 与图日志](evidence/20261129/experiment7-profile.txt)、[交错 TTFT](evidence/20261129/experiment7-ttft.txt)；原始 trace 在本机 `experiment7-chunked-collectives/results/request-profile-20261129/` |
| 12 buffer 64/128（Qwen2.5-7B TP=2） | 64 和 128 分别单独启动同一模型，rank 0/1 均记录配置值、attention domain 与 communicator 路径 | 64：attention domain=2，self-assigned，`global_comm=absent`；128：同样为 domain=2、self-assigned、无 global communicator | 64/128 配置值均到达 runner/CommInfo 日志，但均未到达目标 communicator 创建 API；因此没有生效后的交错性能数值 | 阻塞在 `ExternalCommManager::GetHcclSubCommDomain()`：只有 `globalComm_ != nullptr` 分支调用 `HcclCreateSubCommConfig` 并设置 `hcclBufferSize`；当前 Qwen TP 路径走 self-assigned 分支。不能声称参数已生效，也没有进行无效参数的性能对照 | [两组 rank 日志摘录](evidence/20261129/experiment12-domain.txt)；完整日志在 `experiment12-hccl-buffer-protocol/results/buffer-independent-20261129/` |
| 2 原生合批归约计数（Qwen2.5-7B TP=2） | profiler 包围原生 runner 的 separate/batch 请求；两条相同 10-token prompt，各生成 16 token | 两请求分开：1,792 次 `hcom_allReduce` + 64 次 `hcom_allGather`；payload 25,115,648 B | 原生 batch 一次推理：896 次 `hcom_allReduce` + 32 次 `hcom_allGather`；payload 25,115,648 B | 合批将请求数减半对应的 collective 调用数减半，通信 payload 总量不变。这是模型原生合批摊薄，不是自定义图融合 | [批处理输出](evidence/20261129/experiment2-batch-control.txt)、[trace 计数](evidence/20261129/experiment2-collectives.txt) |
| 3 通信优先级（独立 TP=2 HCCL 程序） | 运行 FIFO 与 critical-first 提交顺序参考程序；没有改动或接入 Qwen 调度 | FIFO 两轮，critical host-read：rank 0 0.922/1.188 ms，rank 1 1.064/0.970 ms | critical-first 两轮：rank 0 0.445/0.415 ms，rank 1 0.489/0.391 ms | 只证明独立程序可按给定顺序提交并得到正确结果；没有 Qwen decoder 微批就绪事件或模型 scheduler hook，故未接入 Qwen | [独立程序输出](evidence/20261129/experiment3-independent.txt) |
| 9 rank 局部性（Qwen 映射核查；未做近/远模型对照） | 核查当前容器 NPU、PCI 与 NUMA 可见信息 | `npu-smi info` 给逻辑设备 0/1 相同 BDF `0000:02:00.0`；`npu-smi info -t topo` 只显示聚合 NPU32；sysfs 虽显示不同 NUMA 上的 PCI function，但不能将其唯一映射到设备 0/1 | 近端/远端等核数测量：未测；设备到 PCI/NUMA 的 rank 映射证据不足，无法定义可靠近端/远端组 | 没有把 CPU affinity 变化冒充成 rank locality；需先拿到设备 ID 到 PCI function 的稳定映射，当前不能得出通信局部性结论 | [设备与 NUMA 核查](evidence/20261129/experiment9-topology.txt) |

## 实验 7 采集口径

Profile 只包围 `runner.infer()`，发生在 `runner.warm_up()` 之后；对比同一 rank 0、同一 1,600 词 prompt、TP=2。profiler 的请求 trace 覆盖 prefill 和 16-token decode，且没有启动/预热事件。`hcom_allReduce` 的 840 次小消息为 3,584 个 FP16 元素（7,168 B）；大 prefill 通信在 trace 中显示为 `reduceScatterv`/`allGatherv`，调用数、消息尺寸在 A/B 中一致。累计时间是 trace HCCL 事件 duration 之和，不是设备端到端 wall time。

profiler 关闭时，将 max output 设为 1 并交错运行 0/1/1/0/0/1。runner 的计时从生成开始覆盖 prefill 到首个输出 token。两组输出 token 均为 ID 323。原始单次请求日志和完整 trace 未纳入版本控制；仓库内保留指标摘要与关键日志摘录。

## 实验 12 代码路径

ATB 配置中的 `llm.parallel_options.hccl_buffer` 已进入 `CommInfo::bufferSize_`。在 `ExternalCommManager::GetHcclSubCommDomain()` 中，仅 `globalComm_ != nullptr` 分支会执行 `HcclCommConfigInit`、将 `commInfo->bufferSize_` 写入 `config.hcclBufferSize` 并调用 `HcclCreateSubCommConfig`。本机目标 attention 使用 domain 2，但路径日志为 `route=self-assigned global_comm=absent`。当前版本没有向该 self-assigned communicator 提供受支持的 buffer 参数入口；强行创建第二套 HCCL communicator 会改变 communicator 生命周期/同步协议，不能当作等价的参数透传修复。因此本轮以两套独立日志定位阻塞，不报告虚假的 64/128 生效结果。
