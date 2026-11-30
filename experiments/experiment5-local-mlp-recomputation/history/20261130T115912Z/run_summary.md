# 实验 5 最终验收结果

运行：`experiment5-local-mlp-recomputation-20261130T115912Z`。五配置、双 rank、每配置 160 个输出 token，全部正常退出。采集脚本退出码 0，写入 `COMPLETE` 与 `ACCEPTED`，无 `QUALITY_FAILED`。

## 验收

- Baseline、V1、R4、R8、R16 的两个 rank 全部输出 160 token，与本轮 Baseline token 序列一致。
- 159 个 decode 步的程序计数全部通过，R16 每 rank 6,360 次（40/步），Baseline 8,904 次（56/步）。
- 前 16 个 decode 步的 profiler 事件计数分别为每 rank 896、864、832、768、640 次，全部通过。窗口排除 prefill 和加载。
- 各配置均完成设备同步、HCCL 关闭、显存清理并正常退出；未触发 300 秒超时。
- 原始 trace → `python3 tools/plot.py experiment5` → 终端指标、CSV、PNG 均成功。

## 测量结果

| 配置 | AllReduce/步/rank | rank 0 采样累计事件 ms | rank 1 采样累计事件 ms | rank 0 前向步骤累计秒 |
|---|---:|---:|---:|---:|
| Baseline | 56 | 21.108 | 37.344 | 26.862 |
| V1 | 54 | 69.256 | 14.414 | 28.185 |
| R4 | 52 | 22.583 | 14.636 | 29.682 |
| R8 | 48 | 48.388 | 38.933 | 32.372 |
| R16 | 40 | 56.131 | 42.460 | 37.730 |

**R16 的调用数和逻辑输入减少 28.57%，但这轮累计通信事件时长没有下降，前向步骤累计时间也增加。** 这是单轮固定提示词的链路和质量验收，不是重复性或广泛质量保证。事件时间可重叠，不是物理链路墙钟时间；前向计时排除加载及 trace 解析，来自 profiler 运行。

修订保持两份连续 FP16 分片与本地求和边界，并增加同步清理。早期分歧位于候选分数并列边界；旧失败数据保留用于追溯，不冒充本轮测量。

[质量核验](quality.json) · [验收明细](validation.csv) · [通信汇总](communication_summary.csv) · [通信样本](communication_samples.csv)。
