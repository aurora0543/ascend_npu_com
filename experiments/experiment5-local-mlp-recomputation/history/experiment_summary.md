# 实验 5 实测汇总

来源：此前 TP=2 实测保存的第二版报告、`v2_summary.json` 及各配置 `analysis/` JSON，结果文件已归档在本目录。以下为既有真实运行数据的整理，不是本次重跑。

## TP=2 通信量与资源成本

| 配置 | 复制 MLP 层 | AllReduce 次数 / Decode Token / Rank | 真实 159-token 请求计数（每 rank） | 减量 | 每 rank 省去逻辑输入 / Token | 每 rank 新增 FP16 权重 |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 无 | 56 | 8,904 | — | 0 | 0 |
| V1 | 0–1 | 54 | 8,586 | 3.57% | 14,336 B | 388.5 MiB |
| R4 | 0–3 | 52 | 8,268 | 7.14% | 28,672 B | 777 MiB |
| R8 | 0–7 | 48 | 7,632 | 14.29% | 57,344 B | 1,554 MiB |
| R16 | 0–15 | **40** | **6,360** | **28.57%** | **114,688 B** | **3,108 MiB** |

每个保留的 Decode MLP AllReduce 输入仍是 3,584 个 FP16 元素，即 7,168 B/Rank。表中“省去逻辑输入”按已删除 collective 的调用数计算，不是物理链路字节测量。两个 Rank 都核验了 159 个 Decode step 的实际 HCCL 事件及逐层位置。

## 通信事件时间、主机调用时间、计算和 API 代价

设备时间取前 128 个完整 Decode step；host 时间为 HCCL 调用区间。计算时间为 28 层 MLP GEMM 累计值。R4 rank 0 的 HWTS 时间未采到，保留空值。

| 配置 | rank 0 设备通信 ms/token | rank 1 设备通信 ms/token | rank 0 host HCCL ms/token | rank 1 host HCCL ms/token | rank 0/1 MLP GEMM ms/token | 平均 TPOT | 平均 E2E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 2.099 | 2.402 | 15.451 | 16.490 | 32.989 / 32.937 | 51.482 ms | 8.316 s |
| R4 | — | 2.077 | 17.045 | 17.689 | — / 37.217 | 55.588 ms | 8.948 s |
| R8 | 1.138 | 2.353 | 18.064 | 18.490 | 42.318 / 42.248 | 60.742 ms | 9.767 s |
| R16 | **1.084** | **1.341** | 22.613 | 22.068 | 51.729 / 51.481 | 69.311 ms | 11.143 s |

R16 相对 Baseline 的设备通信区间在 rank 0/1 分别减少 48.4%/44.2%；host 调用区间和本地 MLP 计算时间增加。性能与通信记录分列报告。

## 输出一致性

六个定长性能请求和三个自然 EOS 样例的输出 token 序列与 Baseline 一致。复制层配置的平均 TPOT 随层数增加；FP16 logprob 非逐位相同，R16 最大绝对差 0.01953125。质量文件同时记录每例 token 数、结束原因和可用 logprob 数。

## 校验依据

- [完整第二版报告](recorded_report_v2.md)
- [机器可读汇总](v2_summary.json)
- [质量对照](quality_comparison.json)
- [四配置 HCCL 计数、设备时间和层 trace 摘要](profiles/)
- [复制容量公式](capacity_model.md)
- [预算输入](evidence/replication_budget.json)
- [原始结果校验记录](evidence/v2_verification.txt)
