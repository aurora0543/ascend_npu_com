# MindIE 显存优化实验


> 当前范围与结果优先阅读 [METHOD_RESULTS.md](METHOD_RESULTS.md)：不再扫描容量边界，不扩展单卡，不研究KV/Prefix方向。

> 研究范围更新：后续只验证固定双卡资源下的权重加载OOM与优化后实际推理。单卡前三轮为前期证据，不再扩展；KV Swap/C8修复已取消。最新方案见 [MULTICARD_PLAN.md](MULTICARD_PLAN.md)。
最新的资料核查、证据问题修订、CPU权重offload候选及性能目标见 [RESEARCH.md](RESEARCH.md)。后续方案采用问答助手目标TTFT p95≤5秒、TPOT p95≤250ms；当前旧测试中的2秒/100ms仅为历史口径。本轮研究未启动新实验。

本实验单独评估 14B FP16 在单张 310P3 上的可部署性，以及两卡 TP=2 下的服务性能/显存变化。现有基线是 14B FP16、双卡 TP=2、50 个相同前缀请求；本目录沿用同一 AIS-Bench 请求生成与 TTFT/TPOT/SLO 指标。

## 能力核对（MindIE 3.1.0 / ATB-Models）

| 方法 | 可执行方式 | 解释与限制 |
|---|---|---|
| KV cache 量化 | 权重目录元数据 `quantization_config.kv_quant_type=C8` | 不是 MindIE JSON 开关。必须用匹配模型的 ATB 权重转换脚本生成/校验权重；DeepSeek-R1-Distill-Qwen-14B 尚未完成转换和兼容性验证。 |
| PagedAttention | ATB serving 的注意力/KV cache 执行路径 | 已由运行时实现；`cacheBlockSize` 是分页块大小，不是打开/关闭开关。本实验记录实际配置，不将其伪装成 A/B 因素。 |
| 前缀缓存 | `ModelConfig.plugin_params` 的 `prefix_cache` 插件 | 服务侧配置开关；用完全相同的共享前缀工作负载对照。 |
| 分层卸载 | `cpuMemSize` / `npuMemSize` 为模型实例内存预算字段 | 官方配置说明主要用于 KV cache 预算；不能据此宣称权重 CPU/NPU 自动分层卸载。要测权重卸载须先确认该后端支持的具体实现。 |
| 动态批处理 | `ScheduleConfig.maxBatchSize`、prefill 预算 | 服务调度器已有能力；以原始默认值为基线，测 batch 上限变体。 |
| 权重量化 | 离线权重转换（W8A8/W8A16 等） | 不可仅改 MindIE JSON。需目标架构支持的转换器、量化校准和模型目录；与 FP16 对比精度后才可报告收益。 |

## 矩阵与精度

先跑 FP16 TP=2 基线，再跑 FP16 单卡基线、TP=2 前缀缓存和 TP=2 动态 batch。单卡启动/加载失败照样留存完整日志和峰值显存，作为容量边界结果。INT8 KV 与权重量化在转换工具明确支持该 checkpoint 后再加入矩阵，不得用伪造元数据冒充量化。

容量实验的主要结果是服务能否启动、权重加载是否完成、请求成功率和峰值 NPU 内存；性能实验保持 50 并发、相同 1800-token 输入上限及 128-token 输出上限，并比较 TTFT、TPOT、请求成功率、SLO 通过率与 NPU 峰值占用。至少重复 5 轮并报告中位数和离散程度。

量化精度单独评估：逐条固定 prompts、greedy 解码、相同 tokenizer/长度参数，记录 FP16 与量化模型输出；跑 AIS-Bench/仓库已有质量集，并做 token-level exact match、输出差异率及任务集准确率（如有标注）。没有标注的生成对比只能称输出一致性，不能称模型准确率。

`compare_quality.py` 已提供固定 prompt 的双端点输出对照脚本；它输出逐条原文、token exact match 和 token 编辑相似度，明确标为输出一致性。量化服务与 FP16 服务都启动后可运行：

```bash
python3 experiments/memory-optimization/compare_quality.py \
  --prompts experiments/memory-optimization/history/20261208T065309Z/prefix-cache-tp2/prompts.jsonl \
  --tokenizer models/DeepSeek-R1-Distill-Qwen-14B-FP16 \
  --baseline-url http://127.0.0.1:1025/v1/chat/completions \
  --candidate-url http://127.0.0.1:1125/v1/chat/completions \
  --model deepseek_r1_distill_qwen_14b \
  --output results/memory-optimization/quality/quantized-vs-fp16.jsonl
```

## 运行

`run.sh` 使用已有 50 并发 AIS-Bench harness，默认 14B FP16。请在有 MindIE 3.1.0 与 NPU 的环境运行。每轮结果和失败日志都会归档到 `history/<UTC时间>/<profile>/`，中间结果保留在 `results/`。

```bash
bash experiments/memory-optimization/run.sh baseline-tp2
bash experiments/memory-optimization/run.sh baseline-single
bash experiments/memory-optimization/run.sh prefix-cache-tp2
bash experiments/memory-optimization/run.sh dynamic-batch-tp2
```

量化权重在两卡各预留 18 GiB（每卡启动前约 24 GB 可用）的容量压测：

```bash
MODEL_DIR="$PWD/models/DeepSeek-R1-Distill-Qwen-14B-W8A8" \
  RESERVE_GIB=18 AIS_BENCH_CONCURRENCY=16 AIS_BENCH_OUTPUT_TOKENS=64 \
  bash experiments/memory-optimization/run-24gb.sh
```

`run-24gb.sh` 支持 `AIS_BENCH_PROFILE=prefix-cache-tp2` 和 `AIS_BENCH_DEVICE_IDS=0` 等变量；reserved memory 是用持有 NPU tensor 模拟的真实占用，MindIE warmup 对未预留的显存不会可见。W8A8 转换命令及 W8A8+C8 兼容性失败详见 `RESULTS.md`。

本轮实测结果及不能完成的量化路径均记录在 `RESULTS.md`。
