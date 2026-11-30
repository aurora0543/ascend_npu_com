# 实验 5 修复后重测

运行：`experiment5-local-mlp-recomputation-20261130T105608Z`。当前 PyTorch/HCCL 实现，一轮五配置，每配置完整生成 160 token（159 decode 步）。旧 MindIE 历史数据未沿用。

## 修复验证

显式关闭逐形状 JIT 编译后，Baseline 的前向步骤累计约 26.8 秒（此前超过 37 分钟仍未完成）。V1、R4、R8、R16 约为 28.1、29.4、32.0、37.4 秒。它们排除了模型加载与离线 trace 解析等待，且是 profiler 运行中的计时，不是未采集时的性能基准。

改用每 rank 的 NPU-only torch_npu profiler，在前 16 个 decode 步采样，排除 prefill 和模型加载；不再用外层 msprof 包裹 torchrun。每配置 300 秒硬超时。五配置均完成采集、解析与计数核对。

## 采样通信结果

| 配置 | 每 rank 每 decode token 调用数 | 16 步调用数/rank | rank 0 累计事件 ms | rank 1 累计事件 ms |
|---|---:|---:|---:|---:|
| Baseline | 56 | 896 | 68.089 | 14.871 |
| V1 | 54 | 864 | 17.528 | 30.623 |
| R4 | 52 | 832 | 14.433 | 57.148 |
| R8 | 48 | 768 | 18.416 | 49.549 |
| R16 | 40 | 640 | 18.241 | 63.878 |

调用数与逻辑输入减量经实际事件核对。累计时间方向在两个 rank 间不同，单轮不证明稳定时间收益。事件时长可能重叠，不是物理链路流量或端到端通信墙钟时长。前 16 个 decode 步的输入 token 在各配置间一致。

## 输出质量检查失败

每配置两 rank 生成序列彼此一致；R4、R8 的全部 160 个 token 与 Baseline 一致。V1 和 R16 从第 108 个输出 token 起不同（JSON 中零基索引 107）。FP16 分片归约与完整 MLP 的运算顺序不同，可能导致贪心输出分岔，但本轮未证明具体原因；不能宣称 V1/R16 的输出等价。`QUALITY_FAILED` 与通信采集 `COMPLETE` 分别记录。

[逐配置、逐 rank 指标](measurements.csv) · [质量对照](quality.json)。原始 trace 保留在本机 results。

`python3 tools/plot.py experiment5` 已贯通原始 trace → 指标输出 → CSV → 图，并醒目标注输出质量失败。
