# 实验 9：通信感知的 rank 放置

## 本机拓扑核查（2026-11-28）

设备是双卡 Ascend 310P3，MindIE TP=2 中 backend rank 0/1 分别映射 `device_id 0/1`。`npu-smi info` 对两卡都显示 PCI 地址 `0000:81:00.0`，不能用该输出区分设备；`npu-smi info -m` 显示 chip logic ID 0、1，但设备到 PCI 的映射存在歧义。

Sysfs 和 `lspci -tv` 可见四个 Huawei accelerator PCI function：`0000:01:00.0`、`0000:02:00.0` 位于 NUMA 0（CPU 0–23）；`0000:81:00.0`、`0000:82:00.0` 位于 NUMA 2（CPU 48–71）。当前 MindIE/ATB 日志中，rank 0/device 0 和 rank 1/device 1 都被 ATB-Models 的 PCIe 查询映射为 NUMA 2：rank 0 绑定 CPU 48–59，rank 1 绑定 CPU 60–71。`npu-smi` 拓扑无法唯一映射两张逻辑卡到 PCI function；Qwen profiler 的通信矩阵报告 HCCS transport，故以请求级 profile 作为链路类型证据。

ATB-Models 支持 `BIND_CPU=0/1`。已做短探索 A/B，沿用实验1 MindIE Qwen2.5-7B FP16 服务、双卡设备和相同短请求：

| 绑核 | 运行目录 | baseline TTFT 中位数 | TPOT 中位数 | 请求耗时中位数 |
|---|---|---:|---:|---:|
| 开启（默认） | `../experiment1-prefix-cache/results/20261128T121408Z/` | 117.620 ms | 51.919 ms | 273.534 ms |
| 关闭 | `../experiment1-prefix-cache/results/20261128T121951Z/` | 113.219 ms | 52.780 ms | 271.696 ms |

每组只有 2 个测量请求，TTFT差约 3.7%，并且关/开组非交错重复；profile组中 Reduce_Inline count/time 和 task size 相近（622/56.556 ms/995,950,592 B vs 637/56.639 ms/996,058,112 B）。Notify_Wait 虽有差异，但采集范围包括启动和预热，不能作为请求级暴露等待。`HcclOpReport` all-reduce total 与 task-level 数据不一致，故不采用该字段做此探索比较。没有证据证明绑核改善通信；prefix_cache arm 的偶发 TTFT 尖峰也说明短负载波动较大。完整输出见 [`results/20261128-exploratory.md`](results/20261128-exploratory.md)。

## 结论与后续

本机当前两张卡都在 NUMA 2，缺少把一张卡放到另一个 NUMA 节点的硬件拓扑；关闭 ATB 绑核只改变 CPU 调度范围。要继续做有意义的通信局部性对照，需从宿主机确认容器设备映射到 PCI function 的稳定对应关系，并至少交错重复默认绑核/关闭绑核各 5 次，同时采集成对 HCCL profiler。若通信指标无稳定下降，则以“当前双卡拓扑未提供可验证的 rank locality 通信收益”结项。

MindIE 服务退出时 daemon 会在 SIGTERM 清理过程中 abort，脚本随后按现有逻辑清理 backend；实验请求和 reporter 均完成，`npu-smi` 确认结束后无运行进程。日志中的 abort 属于服务关闭阶段，不应当作推理正确性失败。

2026-11-29 再核查当前执行环境：`npu-smi info` 将逻辑设备 0 和 1 都报告为 BDF `0000:02:00.0`，`npu-smi info -t topo` 只给出聚合 `NPU32` 行；sysfs 可见 NUMA 0/2 上有不同 Huawei PCI function，却没有设备 ID 到 function 的唯一映射。由于无法判定哪个 rank 的 NPU 近/远于 CPU 节点，本轮没有做等核数近端/远端对照。原始拓扑摘录见 [`evidence/20261129/experiment9-topology.txt`](../evidence/20261129/experiment9-topology.txt)。
