# 红色任务：当前路线无法实现或实测无收益

红色表示已实测当前实现没有通信收益，或关键硬件/接口条件缺失且当前环境没有现实推进路径。对应实验目录和脚本已删除；日志摘要留在 `evidence/20261129/` 作为停止依据。只有更换环境或取得新的受支持接口后才重新立项。

| 实验 | 已有证据 | 当前路线为何不可实现/不值得继续 | 重新考虑条件 |
|---|---|---|---|
| 3 通信优先级 | Qwen DAP paired-prefill 五次 profile 中，AllReduce 56→112 次（每次 FP16 消息 100,352→50,176 B）、AllGather 2→4 次，payload 不变；AllReduce 事件时长中位数 1.406→5.062 ms；profiler-on runner 时延 5.946→6.980 s | 直接把两请求送入已有双流 DAP 图后，collective 启动次数翻倍、通信累计时间和请求时间都变差；独立 critical-first 程序的 host-read 优势没有迁移到真实模型 | 出现能减少通信启动或显著隐藏 HCCL 等待的新调度实现后再重开 |
| 4 算法选择 | `HCCL_ALGO` Ring/Pipeline 配置在本机 TP=2 profiler 中均选中 RING | 当前 310P3 双 rank HCCL collective 没有形成真实算法切换，继续测时延只会比较噪声或不同操作 | HCCL 版本/拓扑变化且 profiler 证明合法配置可改变算法标签 |
| 6 异步双缓冲 | Qwen `ASYNC_WRITE` 未减少 TP collective；独立 pipeline 比串行慢约 4.5% | 当前异步路径写 KV cache，不是 TP 激活通信；现有代理也未显示可抵消的重叠收益 | 新模型图给出明确可流水的 TP 激活生产者/消费者区间 |
| 7 分块 collective | Qwen 图含两个 AllReduce 节点，但请求 trace 调用数与 payload 不变；HCCL 事件时间 +22.56%，TTFT +25.05% | 该实现完整计算后再切分，缺少通信实现支持的 chunk hook/有效 overlap；实测反而变慢 | 有真正分块 collective API，并能使 GEMM 与归约重叠；需从新基线重新验证 |
| 8 计算通信重叠 | FlashComm Qwen A/B payload +0.88% 且更慢；双流代理慢约 4.5% | 当前 Qwen 图没有能安全重排的独立计算段，已测路径增加代价而未减等待 | 新 ATB 图明确暴露独立计算与通信依赖，并且 profile 显示可隐藏等待 |
| 9 rank 局部性 | `npu-smi` 把逻辑设备 0/1 显示成同一 BDF，拓扑只暴露聚合 NPU32；无法唯一映射 PCI/NUMA | 当前容器无法可信构造同卡近端/远端 CPU 对照，绑核只能改变 CPU affinity，不能证明 NPU 通信 locality | 换用设备到 PCI/NUMA 映射明确且两种亲和性都可用的主机 |
| 12 HCCL buffer/protocol | 64/128 两组两 rank 均报告 attention domain=2、`self-assigned global_comm=absent` | `ExternalCommManager::GetHcclSubCommDomain()` 只有 global communicator 分支调用 `HcclCreateSubCommConfig`；当前 communicator 路径没有已支持的 buffer 透传入口，参数未作用于目标域 | ATB/HCCL 提供适用于 self-assigned domain 的正式配置创建 API，并能验证句柄和 buffer 在两 rank 生效 |

明细数据和日志摘录：

- [实验 7 trace 与性能](evidence/20261129/experiment7-collectives.txt)、[TTFT](evidence/20261129/experiment7-ttft.txt)
- [实验 3 DAP 模型 trace](evidence/20261129/experiment3-dap-profile.txt)及[独立顺序程序](evidence/20261129/experiment3-independent.txt)
- [实验 9 拓扑](evidence/20261129/experiment9-topology.txt)
- [实验 12 domain 日志](evidence/20261129/experiment12-domain.txt)
- 实验 4/6/8 的旧结果与模型级 A/B 汇总保留在 `EXPERIMENT_NOTES.md`、实验 2 README 的历史数据及此前提交中；不再保留重复的红色实验操作目录。
