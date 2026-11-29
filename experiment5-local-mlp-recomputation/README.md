# 实验 5：选择性 MLP 本地重计算

在 TP=2 的 Qwen2.5-7B FP16 Decode 中，选定 MLP 层在每个 rank 加载完整 gate/up/down 权重并各自计算完整 MLP，该层不再创建 MLP AllReduce；Attention 和未选中的层仍按 TP=2 分片。用额外权重和计算换掉小消息同步。

## 实测结果

每复制一层，每 rank 新增 **194.25 MiB** 权重，并省去每 Decode token 一个 7 KiB/Rank 输入的 MLP AllReduce。

| 配置 | 复制层 | AllReduce/Token/Rank | 减少 | 省去逻辑输入/Token/Rank | 额外权重/Rank | 平均 TPOT |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 无 | 56 | — | 0 | 0 | 51.482 ms |
| V1 | 0–1 | 54 | 3.57% | 14,336 B | 388.5 MiB | 53.707 ms |
| R4 | 0–3 | 52 | 7.14% | 28,672 B | 777 MiB | 55.588 ms |
| R8 | 0–7 | 48 | 14.29% | 57,344 B | 1,554 MiB | 60.742 ms |
| R16 | 0–15 | **40** | **28.57%** | **114,688 B** | **3,108 MiB** | 69.311 ms |

R16 前 128 个完整 Decode step 的设备侧累计通信：rank 0 从 2.099 降到 **1.084 ms/token（−48.4%）**，rank 1 从 2.402 降到 **1.341 ms/token（−44.2%）**。host HCCL 调用区间和本地 MLP 计算时间随复制层数增加，TPOT 和 E2E 也上升；通信收益与计算代价分列，不合成单一速度结论。

六个定长性能请求和三个自然 EOS 样例的输出 token 序列与 Baseline 一致；FP16 logprob 非逐位相同，R16 最大绝对差 0.01953125。

以上为此前在双卡 310P3 上完成并保存的实测数据，本次未重跑。复跑用的源码后续补充，当前交付包含结果、配置和校验记录。

## 数据位置

- [完整汇总](results/experiment_summary.md)、[第二版报告](results/recorded_report_v2.md)、[机器可读汇总](results/v2_summary.json)
- [质量对照](results/quality_comparison.json)、[容量公式](results/capacity_model.md)
- [四配置 HCCL、设备时间和逐层 trace](results/profiles/)、[校验记录](results/evidence/v2_verification.txt)
