# 实验 5 · 重计算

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

## 运行重建工程

历史测量使用 MindIE Service。原工程源码遗失，本目录按保存的逐层权重和归约记录重建了独立的 PyTorch/HCCL 推理入口。两条路径使用相同的 Attention 与 MLP 分片规则。历史 ATB 图、服务调度及 profiler 时间以归档为准。

在已配置 CANN、匹配版本的 PyTorch 和 torch_npu 的双卡 Linux 环境中执行。使用 Transformers 4.46.3 的 Qwen2 eager attention；主机须能同时加载两个进程的 checkpoint，各卡须容纳对应权重及 KV cache。

```bash
cd experiments/experiment5-local-mlp-recomputation
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
export MODEL_DIR="$PWD/../../models/Qwen2.5-7B-Instruct"
export ASCEND_RT_VISIBLE_DEVICES=0,1
bash run_ab.sh --tokens 160
```

脚本从同一提示词分别运行 Baseline、V1、R4、R8、R16。每个进程先在 CPU 切分权重，再将本 rank 的模型放上 NPU。两个 rank 都保留完整词表输出层，使用贪心解码。首 token 来自预填充，其余步骤逐次累计实际调用的 AllReduce 和输入字节。每次运行新建结果目录，按配置和 rank 保存 JSON，终端对照每 token 指标及生成序列。设备通信时间需从目标机 profiler 采集；下列归档提供此前 MindIE 的实测时间。

## 数据位置

- [历史资料索引](history/README.md)、[完整汇总](history/experiment_summary.md)、[第二版报告](history/recorded_report_v2.md)、[机器可读汇总](history/v2_summary.json)
- [质量对照](history/quality_comparison.json)、[容量公式](history/capacity_model.md)
- [四配置 HCCL、设备时间和逐层 trace](history/profiles/)、[校验记录](history/evidence/v2_verification.txt)

## 验收

在本轮 根目录 results/experiment5-local-mlp-recomputation-时间码 下检查五个 layers-* 目录，每个目录应有 rank0.json 和 rank1.json。默认 160 个输出 token 对应 159 个 decode 步；将 allreduce_calls 和 logical_input_bytes 分别除以 decode_steps。Baseline 应得到每 rank 每步 56 次、401,408 B，R16 应得到 40 次、286,720 B。脚本同时检查本轮各组生成 ID 与本轮 Baseline 一致。若显存不足，请检查是否另有服务占卡以及每卡实际可用显存；R16 还需容纳额外复制权重。

原始结果、提取命令及绘图输出位置见[根目录运行说明](../../README.md)。
