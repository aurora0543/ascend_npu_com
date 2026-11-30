# 实验 3 · DAP 双微批预填充

以两个相同的七 token 请求比较标准 batch=2 与 DAP 双微批。每组预热后执行五次，每条请求生成一个 token。包装器按 MindIE-LLM 3.1.0 的 Qwen 接口重建：共享 KV cache，按请求拆分 token、位置、槽位和块表，调用 dap_forward 后按原顺序合并输出。

## 运行与核验

从本目录在双卡 Ascend 主机执行。ATB_ROOT 应包含 atb_llm/conf/config.json 和 examples/run_pa.py，默认位置为 /usr/local/Ascend/atb-models。

请先按根 README 准备环境和 Python 依赖。[运行环境](../README.md#运行环境)

```bash
export MODEL_DIR=/absolute/path/to/Qwen2.5-7B-Instruct
bash run_ab.sh
```

启用 profiler 的单次运行结束后，本轮 `analysis/experiment3-comparison.csv` 提供优化前后对照。同目录还有逐配置 CSV、逐样本 CSV 和 PNG。成功后写入 `analysis/COMPLETE`。

脚本为两组生成独立配置，固定关闭 FlashComm，仅切换 micro_batch 开关。每组目录保存配置、run.log、两个 rank 的 trace、trace_metrics.csv 和 rank 0 的 outputs.json。成功退出要求两个 rank 各调用五次 DAP、每组每 rank 有五份有效通信 trace，并且两组的生成文本和长度逐轮一致。出现缺少 dap_forward 或图初始化失败时，核对 ATB-Models 的版本与 Qwen 图支持。

按 rank 分组，取五次 event_ms 的中位数，比较每次的 calls 与 logical_bytes。原双卡实测在 rank 0 上从 58 次增至 116 次，载荷均为 5,974,016 B。[历史逐轮记录](results/recorded_trace_summary.txt)

成功轮次保存到仓库根目录的 `results/`，并写入 `COMPLETE`。
