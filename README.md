# Ascend MindIE 通信优化

项目针对 Qwen 推理检查模型并行通信开销，当前基线为双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、ATB-Models 和 Qwen2.5-7B-Instruct FP16。实验包括 MindIE 服务端测试、ATB-Models 本地 runner 和 CANN HCCL Test；这三类结果分别标明，避免把独立微基准当成模型收益。

仓库 Markdown 入口只有三份：

- [本文件](README.md)：项目简介、当前进度、依赖和复跑入口。
- [已验证实验](已验证实验.md)：有效结果，以及已实现但无通信收益的实测结果。
- [放弃实验](放弃实验.md)：因硬件、内存或软件接口缺失而无法形成有效实验的路线。

## 当前进度

- **实验 1**：MindIE prefix cache 在 TP=2 Qwen 上将 TTFT 中位数从 138.838 ms 降到 97.472 ms（-29.8%），9/10 测量请求命中缓存。
- **实验 2**：Qwen 原生合批将两请求的 AllReduce 次数从 1,792 降至 896、AllGather 从 64 降至 32，payload 不变。关闭 profiler 后 6 次/组的两请求完成时延中位数从 1.546 s 降到 0.777 s（-49.7%）。这是当前最明确的模型级通信启动收益；自定义 pack/INT8 尚未接入 Qwen 图。
- **实验 10**：Qwen TP=2 runner 可运行，短请求 E2E 中位数约为 TP=1 的 55%。
- 已实现并测得指标但没有通信收益的路径（3/6/7/8）归在“已验证”；没有形成目标配置有效对照的算法 selector、NUMA locality、PP/层切分、ATB buffer 透传和 zero-copy 归在“放弃”。

MindIE Service 没有通用 Qwen 服务端点配置；实验 1 使用本机 MindIE 服务脚本，其余 Qwen 实验通过 ATB-Models runner。本仓库不包含模型权重、服务密钥或原始 profiler 数据，只保留必要的结果摘录与汇总。模型默认路径为 `models/Qwen2.5-7B-Instruct`，大文件由 Git 忽略。

## 软件环境

- Python 3.11、PyTorch/torch_npu、MPICH。
- CANN 默认 `/usr/local/Ascend/cann-9.0.1`。
- ATB 默认 `/usr/local/Ascend/nnal/atb`。
- ATB-Models 默认 `/usr/local/Ascend/atb-models`。

统一环境入口会加载上述 CANN/ATB/ATB-Models 环境；安装路径可分别通过 `CANN_ENV`、`ATB_ENV`、`ATB_MODELS_ENV` 覆盖：

```bash
tools/with_ascend_env.sh python3 -c 'import torch, torch_npu; print(torch.__version__)'
```

## 复跑入口

### Qwen separate/native-batch A/B（实验 2）

```bash
./experiment2-collective-fusion/run_qwen_batch_ab.sh
```

默认关闭 profiler，交错 separate/batch/batch/separate 三轮，每组 6 个样本。输出与日志保存在 `experiment2-collective-fusion/results/`。可用 `MODEL_DIR`、`BATCH_CONTROL_ROUNDS`、`MAX_OUTPUT_LENGTH`、`RESULT_DIR` 和 `ASCEND_RT_VISIBLE_DEVICES` 覆盖默认值。收集请求 trace 时设置 `ATB_PROFILING_ENABLE=1`；profile 结果不要和无 profiler 的时延混在一起。

同目录还有两个独立 HCCL 代理：

```bash
tools/run_proxy_experiments.py --only 2,2-int8 --dry-run
tools/run_proxy_experiments.py --only 2,2-int8
```

### HCCL 小消息扫描（实验 5）

```bash
experiment5-small-message-collectives/run_hccl_test.sh
```

脚本用 CANN 自带 `hccl_test` 临时构建双卡 AllReduce；可用 `START_SIZE`、`END_SIZE`、`ITERATIONS`、`WARMUP`、`HCCL_BUFFSIZE` 和 `ZERO_COPY=1` 调参。

### Prefix cache（实验 1）

```bash
./experiment1-prefix-cache/run_prefix_cache_ab.sh
```

默认使用 msprof。`PROFILE=0` 关闭 profiler；`MODEL_DIR`、`N_REQUESTS`、`PREFIX_WORDS`、`MAX_TOKENS`、`PORT` 可调整。此脚本启动/停止 MindIE Service，运行前确认本机服务实例和端口状态。

### Qwen TP=1/2（实验 10）

```bash
tools/with_ascend_env.sh torchrun --standalone --nproc-per-node=2 \
  experiment10-parallel-strategy/run_repeated.py \
  --model_path "$PWD/models/Qwen2.5-7B-Instruct" \
  --tp 2 --pp 1 --max_batch_size 1 --max_input_length 128 \
  --max_output_length 24 --input_texts 'Explain tensor parallelism briefly.'
```

TP=1 时将 `--nproc-per-node=1 --tp 1`。设置 `ASCEND_RT_VISIBLE_DEVICES=0,1`、`BENCH_REPEAT=5` 可固定设备和重复次数。

## 目录约定

- `experiment1-*`、`experiment2-*`、`experiment5-*`、`experiment10-*`：仍需复跑的入口代码和配置；实验状态、结果、限制和判读规则集中在两个实验汇总文档。
- `evidence/20261129/`：小体积、可版本控制的关键 profiler 计数和日志摘录。
- `tools/`：环境 wrapper、代理实验入口、OpenAI 请求基准与 HCCL 报告解析器。
- `results/`、模型权重、原始 trace、编译产物：本地产物，不提交到 Git。

新实验记录应固定输入和设备、分开跑 profiler 与性能组、逐 token 校验模型输出，并保存最小复核证据。通信调用、payload、通信时间和端到端时延分别报告；单有请求变快不足以证明通信开销下降。
