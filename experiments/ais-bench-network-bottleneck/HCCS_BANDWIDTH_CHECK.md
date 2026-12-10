# HCCS 带宽与可控竞争检查

检查日期：2026-12-09（机器 UTC）。目标设备为 Atlas 300I Duo，NPU 32 上的两个 Ascend 310P3 chip（逻辑 ID 0/1）。

## 设备与测量方式

`npu-smi info -t hccs -i 32 -c 0/1` 可读取两个 chip 的 HCCS TX/RX 字节计数、重试数和错误数。`npu-smi info -t hccs-bw` 在该设备上返回“不支持查询”，当前环境无法通过这一命令取得标称链路带宽。进一步的接口核查见 [通信资源控制核查](resource-control-check/README.md)，其中发现 HCCS QoS 和设备 SDMA 资源分组线索，但尚未验证可用的限速机制。拓扑查询只列出单个双芯片 NPU，不能从拓扑输出获得链路速率。

使用仓库 `supplementary-small-message-collectives/run_hccl_test.sh` 构建并运行 CANN 9.0.1 自带的两 rank HCCL AllReduce 测试，rank 使用设备 0/1。采样 HCCS TX/RX 计数差值验证实际流量；`HCCL_TEST` 结果中的 algorithm bandwidth 是有效负载算法带宽，和链路计数器口径不同。

## 实测结果

| 消息大小 | 迭代/预热 | AllReduce 平均算法带宽 | 校验 |
|---|---:|---:|---|
| 1 MiB | 100/10 | 8.98 GB/s | 通过 |
| 2 MiB | 100/10 | 11.94 GB/s | 通过 |
| 4 MiB | 100/10 | 12.24 GB/s | 通过 |
| 8 MiB | 100/10 | 12.47 GB/s | 通过 |
| 16 MiB | 100/10 | 12.55 GB/s | 通过 |
| 32 MiB | 100/10 | 12.58 GB/s | 通过 |
| 64 MiB | 100/10 | 12.61 GB/s | 通过 |
| 16 MiB | 300/20 | 12.50 GB/s | 通过 |
| 32 MiB | 300/20 | 12.54 GB/s | 通过 |
| 64 MiB | 300/20 | 12.57 GB/s | 通过 |

300 次迭代测试中，相邻约 1.63 秒 HCCS 计数样本在 TX 方向最高增长约 28.75 GB（约 17.68 GB/s）；RX 方向对应增长约 28.74 GB（约 17.67 GB/s）。HCCS retry/error 计数为 0。编译阶段及负载停止后计数增长明显较低，说明计数器变化与 AllReduce 负载同步。

## 结论与使用边界

当前可复现的结论是：这对芯片在该 AllReduce 测试中达到约 12.6 GB/s 有效算法带宽；HCCS 硬件计数器观测到的单向流量至少达到约 17.7 GB/s。因此可用持续 HCCL 搬运任务制造强链路竞争。17.7 GB/s 是本次观测到的峰值，不是已确认的标称上限；计数器字节与 AllReduce 算法带宽也不是同一统计口径，不能据此报告链路利用率百分比。

本轮尚未找到可用的按目标速率直接限制 HCCS 的机制。用额外 HCCL/NPU 搬运任务做压力档位时，档位应按实测 HCCS TX/RX 速率定义，并在每档与 AIS-Bench 服务同时运行时采集计数器。它代表同机通信竞争场景，不等价于把链路硬限速到某个固定 Gb/s。当前结果只完成了链路能力和强竞争可行性检查，尚未采集优化后模型在竞争档位下的 TTFT/TPOT。
