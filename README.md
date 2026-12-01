# Ascend MindIE 通信优化实验

## 实验结果

本节记录 2026-12-01 双卡 Ascend 310P3 实测。实验 1 为 2 个 ABBA 配对、每配置 20 条请求；实验 2、3 各 5 次配对；实验 5 为 160-token 单轮、每配置 1 次。通信逻辑字节按 collective 输入计数和 dtype 计算。

### 实验 1：前缀缓存

| 指标 | 关闭缓存 | 开启缓存 | 变化 |
|---|---:|---:|---:|
| HCCL 调用数（device 1，服务窗口中位数） | 9,186 | 9,038.5 | −1.61% |
| HCCL 事件累计时间（device 1，ms） | 3,398.785 | 1,966.802 | −42.13% |
| 逻辑通信载荷（device 1，B） | 2,095,142,400 | 1,940,120,064 | −7.40% |
| TTFT 中位数（ms） | 138.110 | 97.939 | −29.08% |
| TPOT 中位数（ms） | 53.088 | 53.302 | +0.40% |
| 单请求 HTTP 总耗时中位数（ms） | 924.612 | 898.882 | −2.78% |
| 服务进程内存中位数（device 0，MiB） | 39,960 | 39,961 | +1 MiB |
| 服务进程内存中位数（device 1，MiB） | 39,183 | 39,184 | +1 MiB |

### 实验 2：请求合批

| 指标 | 两条请求分开执行 | 两条请求合批 | 变化 |
|---|---:|---:|---:|
| HCCL 调用数（每 rank / 两请求） | 1,856 | 928 | −50.00% |
| 逻辑通信载荷（每 rank / 两请求，B） | 25,115,648 | 25,115,648 | 0% |
| HCCL 事件累计时间（rank 0，ms） | 692.090 | 44.030 | −93.64% |
| HCCL 事件累计时间（rank 1，ms） | 1,156.255 | 317.663 | −72.53% |
| 两请求推理耗时中位数（s） | 38.574 | 19.252 | −50.09% |
| NPU allocator 绝对峰值（每 rank，B） | 8,299,698,688 | 8,300,079,616 | +380,928 B |
| 推理开始后 allocator 峰值增量（每 rank，B） | 417,280 | 798,208 | +380,928 B |
| 每次两请求生成 token 数 | 32 | 32 | 0 |

### 实验 3：DAP 双微批预填充

| 指标 | 标准批处理 | DAP | 变化 |
|---|---:|---:|---:|
| collective 调用数（每 rank / 一次两请求） | 58 | 116 | +100.00% |
| 逻辑通信载荷（每 rank，B） | 5,974,016 | 5,974,016 | 0% |
| HCCL 事件累计时间（rank 0，ms） | 1.605 | 71.439 | +4,350.62% |
| HCCL 事件累计时间（rank 1，ms） | 59.539 | 6.517 | −89.05% |
| 两请求推理耗时中位数（s） | 5.911 | 6.946 | +17.51% |
| allocator 绝对峰值（每 rank，B） | 8,292,692,992 | 8,312,210,432 | +19,517,440 B |
| 推理开始后 allocator 峰值增量中位数（每 rank，B） | 719,360 | 1,330,176 | +610,816 B |
| 配对输出检查 | 5/5 通过 | 5/5 通过 | — |

### 实验 5：局部 MLP 重计算

| 配置 | AllReduce / token / rank | 逻辑输入 / token / rank（B） | 16-token HCCL 时间 rank 0/1（ms） | 前向总耗时 rank 0/1（s） | 平均 Decode 步耗时 rank 0/1（ms） | 首步耗时 rank 0/1（ms） | 每 rank 新增权重（MiB） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline（0 层） | 56 | 401,408 | 14.761 / 37.599 | 26.952 / 26.953 | 167.100 / 167.107 | 383.073 / 383.154 | 0 |
| V1（2 层） | 54 | 387,072 | 16.951 / 34.631 | 28.375 / 28.371 | 175.842 / 175.816 | 415.803 / 416.262 | 388.5 |
| R4（4 层） | 52 | 372,736 | 53.544 / 20.081 | 29.716 / 29.683 | 184.268 / 184.060 | 417.011 / 417.260 | 777 |
| R8（8 层） | 48 | 344,064 | 65.558 / 50.706 | 32.592 / 32.550 | 202.270 / 202.002 | 431.388 / 431.858 | 1,554 |
| R16（16 层） | 40 | 286,720 | 29.056 / 25.759 | 37.703 / 37.695 | 234.361 / 234.308 | 439.625 / 439.711 | 3,108 |

| FP16 输出与精度指标 | Baseline | V1（2 层） | R4（4 层） | R8（8 层） | R16（16 层） |
|---|---:|---:|---:|---:|---:|
| 与 Baseline token 一致率 | 100% | 10.00% | 10.00% | 10.625% | 10.00% |
| 首个不同输出 token（1 起算） | — | 6 | 6 | 6 | 6 |
| 分歧前同上下文 top-8 logits 位置数 | 160 | 6 | 6 | 6 | 6 |
| 共同候选最大绝对 logit 差 | 0 | 0.03125 | 0.03125 | 0.03125 | 0.03125 |
| 共同候选平均绝对 logit 差 | 0 | 0.011556 | 0.011556 | 0.007324 | 0.008138 |
| 分歧位置 Baseline top-1/top-2 间隔 | — | 0.015625 | 0.015625 | 0.015625 | 0.015625 |
| 分歧位置变体 top-1/top-2 间隔 | — | 0.03125 | 0.03125 | 0.03125 | 0.03125 |

### 本节数据文件

- 实验 1：`results/experiment1-prefix-cache-20261201T011056Z/analysis/metrics.csv`
- 实验 2：`results/experiment2-collective-fusion-20261201T013845Z/analysis/metrics.csv`
- 实验 3：`results/experiment3-dap-dual-microbatch-20261201T015018Z/analysis/metrics.csv`
- 实验 5：`results/experiment5-local-mlp-recomputation-20261201T021950Z/analysis/metrics.csv`

## 从零跑完实验 1–5 和 FlashComm

在已安装 CANN 9.0.1、MindIE 3.1.0、ATB-Models、配套 torch/torch_npu 和 C++ 构建工具的双卡 310P3 Linux 开发容器中执行。首次下载模型和构建实验 4 需要网络。

```bash
git clone https://github.com/aurora0543/ascend_npu_com.git
cd ascend_npu_com
python3 -m pip install modelscope safetensors 'transformers==4.46.3' accelerate 'matplotlib>=3.6'
modelscope download --model qwen/Qwen2.5-7B-Instruct --local_dir models/Qwen2.5-7B-Instruct
bash tools/run_all.sh
```

可用 `--only` 只运行指定实验并生成对应的部分汇总表。例如 `bash tools/run_all.sh --only 1,2,3,5` 会跳过实验 4（也不会构建实验 4），并跳过 FlashComm。也接受 `experiment1,experiment2` 形式；省略参数时仍运行全部实验。每个选中实验会同时输出 `analysis/metrics.csv`，按行保存通信指标和延迟、显存/内存等代价；总入口会核验应采集的指标有非空实测值，缺项时明确失败并保留原始目录。

已有仓库和真实 FP16 模型时，在仓库根目录设置 `MODEL_DIR` 后直接执行最后一行。总脚本加载环境、检查设备，按需把默认目录中的 BF16 模型转换为独立 FP16 副本，按顺序调用六个实验入口。实验 4 缺少现成库时，脚本会先构建。终端打印的 `results/suite-*` 包含汇总表、各实验的分析文件副本及运行日志。全部成功后写入该目录的 `COMPLETE`，出错时保留已生成的结果。

这个仓库包含双卡 Ascend 上的若干推理通信对照。实验目标分为三类：减少 collective 调用、降低 profiler 记录的 collective 事件累计时长、观察端到端请求时间。三者不能互相替代：调用数减少不自动等于 HCCL 时间或请求延迟下降；HCCL 事件累计时间也可能重叠，不能当作墙钟时间或物理链路字节数。

## 统一对照表

启用 profiler 的单项实验在本轮 `analysis/` 下生成 `<实验ID>-comparison.csv`，同时输出逐配置 CSV、逐样本 CSV 和 PNG。总脚本依次调用各实验入口，汇总它们产出的对照表为 `comparison.csv`。每行记录同一实验、同一设备和采样窗口内的 baseline 与 variant，列出 HCCL 调用数、累计通信事件时间、逻辑数据量、工作负载耗时、前后变化百分比及输出一致性证据。正百分比表示减少。计时窗口和 profiler 随行保存，实验参数见对应原始运行目录的 `run_metadata.txt`。实验 1 是完整服务采集与单独的 HTTP 请求计时，实验 5 是解码采样窗口与逐步墙钟计时。表中设备纯计算时间和物理链路字节标记为未采集，输出一致性检查覆盖同输入的文本或 token ID。

实验 1 默认关闭 Runtime API 采集，保留 HCCL 和任务时间。诊断时可用 `MSPROF_RUNTIME_API=on bash tools/run_all.sh` 恢复该采集。轻量设置的 310P3 实机验证仍待完成。[CANN msprof 参数说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/devaids/Profiling/atlasprofiling_16_0011.html)

## 当前实验与证据状态

### 实验 1：前缀缓存

已重新完成一轮 ABBA（两个配对），采集、shell 导出、终端指标、CSV 和图均已验证。设备 1 完整服务窗口 HCCL 调用中位数 9,078 → 8,920，累计事件时长 3,492.330 → 2,038.880 ms。窗口包含启动、就绪探测、预热和请求；单轮只用于链路验收。[本轮报告与逐对数据](experiments/experiment1-prefix-cache/history/20261130T091135Z/run_summary.md)

### 实验 2：原生请求合批

最新归档运行是 2026-11-30 的五轮 ABBA 对照，torch_npu profiler 为每个请求、每个 rank 记录 trace。每 rank 对同等两请求工作量的 HCCL 调用中位数从 1,856 降至 928（−50%），逻辑载荷均为 25,115,648 B。每 rank 的逐对累计事件时长中位变化分别为 −78.4%（rank 0，9/10 对下降）和 −19.0%（rank 1，6/10 对下降）；但单独看两 arm 中位数，rank 1 从 713.239 升至 991.809 ms，受极端样本影响。两请求的 `PARunner.infer` 时间中位数从 38.281 s 降至 18.909 s（−50.6%），这是推理时间，不是通信时间。该轮确实采集了通信事件时间，但轮间波动很大，不能把有限样本描述成稳定或因果的通信时长下降。

最新运行的可复核摘要和逐配对指标保存在[本轮摘要](experiments/experiment2-collective-fusion/history/20261130T065028Z/run_summary.md)与[通信 CSV](experiments/experiment2-collective-fusion/history/20261130T065028Z/communication_summary.csv)。较早的同日三轮运行及 11 月 29 日历史运行分别归档在[三轮摘要](experiments/experiment2-collective-fusion/history/20261130T060238Z/run_summary.md)和[历史逐轮数据](experiments/experiment2-collective-fusion/history/20261129T141838Z/communication_summary.csv)。旧运行的逐对变化也很分散：11 月 29 日 rank 0、1 的六对样本中，batch 时长较低的分别为 3 对和 4 对。各轮分别分析，不跨运行合并。解读请看[实验 2 说明](experiments/experiment2-collective-fusion/README.md)。

### 实验 3：DAP 双微批预填充

历史 rank 0 的 collective 次数从 58 增至 116，逻辑载荷不变（5,974,016 B）；当前记录不支持通信开销下降。[逐轮数据](experiments/experiment3-dap-dual-microbatch/results/recorded_trace_summary.txt)

### 实验 4：分块归约图

历史 rank 0 两种模式均为 985 次、662,229,504 B，事件累计时长从 922.215 增至 1,130.221 ms（+22.56%）；16-token 请求的 TTFT 从 459.036 增至 574.035 ms（+25.05%）。两组 token ID 一致。这次单轮运行没有观测到通信或首 token 收益。[trace 摘要](experiments/experiment4-chunked-collective/results/recorded_trace_summary.txt) · [实验 4 测量记录](experiments/experiment4-chunked-collective/measurement.md)

### 实验 5：局部 MLP 重计算

当前入口五配置重测已通过验收：双 rank 全部 160-token 输出与 Baseline 一致，通信事件计数完整，进程正常退出，采集→终端指标→CSV→图均成功。R16 每步每 rank AllReduce 从 56 减至 40（−28.57%），但本轮通信事件累计时长没有下降，前向步骤累计时间从约 26.9 秒增至 37.7 秒。[最终验收报告](experiments/experiment5-local-mlp-recomputation/history/20261130T115912Z/run_summary.md)

### 补充实验 FlashComm

Excel 中的“通信与计算融合”对应 [FlashComm 长输入预填充对照](experiments/flashcomm/README.md)。实验 2 的主表对应请求合批。

### 实验 6：异步写入与双缓冲

历史 `ASYNC_WRITE` 对照中 AllReduce 均为 224 次、AllGather 均为 8 次，HCCS 数据量从 4.658 增至 4.665 MB；单独的双缓冲对照耗时增加约 4.5%。两项测试均未得到可用收益。[实验记录与证据边界](experiments/experiment6-async-write-double-buffer/README.md)

## 运行环境

五项实验和 FlashComm 都有独立采集入口。共同目标环境是两张 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0 和 Qwen2.5-7B-Instruct FP16；各实验还会用到 ATB-Models、torch_npu 或 Transformers，具体以对应实验说明为准。实验 4 还需要与安装版匹配的 C++ 构建环境。

单跑任一实验时，先在同一个 Bash 会话执行下方准备命令，再从仓库根目录运行对应入口。已有完整模型时可跳过下载。模型目录默认为 `models/Qwen2.5-7B-Instruct/`：

```bash
mkdir -p models
python3 -m pip install modelscope
modelscope download --model qwen/Qwen2.5-7B-Instruct \
  --local_dir models/Qwen2.5-7B-Instruct
```

实验 1 要求实际 safetensors 权重和 `config.json` 声明均为 FP16；脚本会核验权重，不会把 BF16 权重仅靠改配置伪装成 FP16。配置 CANN/MindIE 环境并确认设备可用：

```bash
python3 -m pip install safetensors 'matplotlib>=3.6'
export MODEL_DIR="$PWD/models/Qwen2.5-7B-Instruct"
export ASCEND_RT_VISIBLE_DEVICES=0,1
source tools/setup_env.sh
```

若下载到的是 BF16 checkpoint，需先转换权重；只改 `config.json` 不会转换张量。仓库脚本会创建独立的 FP16 副本，且拒绝覆盖已有目标目录：

```bash
python3 supplementary-parallel-strategy/prepare_fp16.py
export MODEL_DIR="$PWD/supplementary-parallel-strategy/model-fp16"
```

选定 FP16 目录后，从仓库根目录执行 `bash tools/check_ascend.sh` 检查命令、分片完整性和可见设备数量，再查看 npu-smi 输出确认设备空闲。实验 1 另外需要 msprof，实验 4 另外需要打过补丁的库。

一次只运行一个双卡实验。采集脚本会把原始数据写入 `results/` 下带 UTC 时间码的目录。不要在采集中运行另一个实验。

### 运行保护与额外指标

实验入口默认整项限时 7200 秒，可通过 `RUN_TIMEOUT_SECONDS` 修改。同一工作副本内的实验共享运行锁。结果卷可用空间低于 `MIN_RESULTS_FREE_MIB`（默认 1024 MiB）时停止采集。退出码 124 表示超时，75 表示该工作副本已有任务，73 表示空间不足。实验 1 默认仅清理本轮识别出的后端。独占容器需要清扫历史遗留的 MindIE 共享内存文件时，可设置 `CLEANUP_STALE_MINDIE_SHM=1`。

实验 1 保存设备占用快照。实验 2 记录每轮及每 rank 的 PyTorch 分配器峰值和耗时。实验 5 的 rank JSON 增加解码步平均耗时与解码期分配器峰值。设备占用快照覆盖整卡，分配器峰值只统计 PyTorch 分配。

## 实验 1 · 前缀缓存

在同一端口按一轮 ABBA 运行 baseline 和 prefix cache 服务配置。每次默认使用 10 条共享前缀请求；设备 1 profiler 窗口覆盖服务启动、预热和请求。

```bash
bash experiments/experiment1-prefix-cache/run_prefix_cache_ab.sh
```

入口自动导出 device 1 的 HCCL 数据库，再生成本轮对照表和图。

## 实验 2 · 原生请求合批

默认五轮 ABBA，每次比较两条请求分别执行与原生 batch=2；脚本核对生成文本和长度。profiler trace 按请求和 rank 配对。

```bash
ATB_PROFILING_ENABLE=1 bash experiments/experiment2-collective-fusion/run_qwen_batch_ab.sh
```

终端摘要同时列出每 rank 的调用数、事件累计时间、逻辑载荷、ABBA 逐对变化和事件时长观测范围，并列两 rank 调用总数。图中的事件时间柱为各 arm 中位数，误差线展示该 arm 配对样本的最小值和最大值。事件累计时长是 trace 中 HCCL 事件 `dur` 的求和；可能重叠，不是设备墙钟耗时或物理链路流量。

## 实验 3 · DAP 双微批

```bash
bash experiments/experiment3-dap-dual-microbatch/run_ab.sh
```

每组保存五份逐 rank 请求 trace、逐请求 `trace_metrics.csv` 和生成结果。绘图按 rank 取五次样本中位数。[配置与验收条件](experiments/experiment3-dap-dual-microbatch/README.md)

## 实验 4 · 分块归约

```bash
bash experiments/experiment4-chunked-collective/build.sh
# 使用构建结束打印的 export BUILT_ATB_MODELS=... 命令
bash experiments/experiment4-chunked-collective/run_model_chunk_ab.sh
```

两种配置各采集一次逐 rank trace。脚本核对建图标记和生成 token 后写入 `COMPLETE`。[构建依赖与故障排查](experiments/experiment4-chunked-collective/README.md)

## 实验 5 · 局部 MLP 重计算

该入口用 PyTorch/HCCL 重建 Baseline、V1、R4、R8、R16 五种配置，每个配置按一轮平衡顺序运行；此轮用于链路验收，不代表重复性测量。需要 Transformers 4.46.3：

```bash
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
bash experiments/experiment5-local-mlp-recomputation/run_ab.sh --tokens 160
```

完整生成 160 token；图表和终端区分全部 decode 步的结构计数与前 16 个 decode 步的 profiler 通信事件累计时长。采集由每 rank 的 torch_npu profiler 自动导出；单配置默认最多 300 秒，超时停止。

## 补充实验 · FlashComm

```bash
bash experiments/flashcomm/run_ab.sh
```

每种配置预热后采一条长输入，检查启用状态、生成结果和两卡 trace。[运行要求](experiments/flashcomm/README.md)

## 输出和复核

```text
results/<experiment>-<UTC时间码>/   本机原始采集，默认不纳入版本控制
  run_metadata.txt                  软件包版本、ATB/仓库提交及采集参数
  analysis/                         本轮逐配置、逐样本和前后对照 CSV，以及 PNG
results/suite-*/comparison.csv      六项实验的统一对照表
plots/history/                      仅保留实验 2 的历史预览
```

结果目录的 `COMPLETE` 表示原始采集通过验收，`analysis/COMPLETE` 表示本轮 CSV 和 PNG 已生成。实验 1 用 `PROFILE=0`、实验 2 用 `ATB_PROFILING_ENABLE=0` 时仅保留请求数据。

原始采集已完成时，可以从仓库根目录重做分析，无需再次启动推理。将下面的实验 ID 和路径替换为本次运行的信息。实验 ID 为 `experiment1` 至 `experiment5` 或 `flashcomm`。

```bash
bash tools/analyze_run.sh experiment1 /绝对路径/结果目录
```

历史数据可直接出图，默认写到 `plots/experiment*-history.png`。

```bash
python3 tools/plot.py experiment1 --history
python3 tools/plot.py experiment2 --history
python3 tools/plot.py experiment5 --history
```

结果中的“逻辑载荷”由 trace 的元素数和 dtype 推导，不是实测物理链路字节。事件累计时间是 profiler event duration 的总和，可能有并行重叠。各实验 README 和归档报告记录窗口边界、设备/Rank、请求数、缺失数据及历史版本；若记录之间口径不同，应分别引用，不合并平均。

## 云端故障定位

| 现象 | 检查与恢复 |
|---|---|
| 缺少模型、模块或库 | 核对 `MODEL_DIR` 和 `source tools/setup_env.sh` 的返回码。实验 4 核对 `BUILT_ATB_MODELS`、固定上游提交和补丁建图标记。 |
| 启动或退出超时 | 先查看该次路径下的日志和 `npu-smi info`。退出 124 表示整项超时。实验 1 另有 `STARTUP_TIMEOUT`，实验 5 的单配置另有 `VARIANT_TIMEOUT`。确认旧进程结束后，在新目录重跑。 |
| 端口冲突 | 实验 1 换用一组空闲的连续端口，`PORT` 是第一项。 |
| 采集目录有 `COMPLETE`，分析目录尚未完成 | 找到该项入口的错误日志，修复后用 `tools/analyze_run.sh` 重做分析。实验 1 的单次导出默认限时 600 秒，可用 `EXPORT_TIMEOUT_SECONDS` 调整。 |
| 采集目录缺 `COMPLETE` | 查看采集退出码、profiler 开关和原始日志。启用 profiler 后重跑失败项。 |
| 输出或 FlashComm 状态校验失败 | 查看该组日志和生成记录。失败轮次保留用于定位，重新采集前核对模型、图配置和补丁。 |

## 其他材料

- [实验 1：脚本与结果细节](experiments/experiment1-prefix-cache/README.md)
- [实验 2：脚本与逐轮结果](experiments/experiment2-collective-fusion/README.md)
- [实验 5：重建入口与重新采集结果](experiments/experiment5-local-mlp-recomputation/README.md)
- [实验 3](experiments/experiment3-dap-dual-microbatch/README.md) · [实验 4](experiments/experiment4-chunked-collective/README.md)
- [实验 6：异步写入与双缓冲](experiments/experiment6-async-write-double-buffer/README.md) · [实验 4 测量记录](experiments/experiment4-chunked-collective/measurement.md)
- [补充测试与适用边界](appendix/README.md)
