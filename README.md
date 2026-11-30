# Ascend MindIE 通信优化实验

这个仓库包含双卡 Ascend 上的若干推理通信对照。实验目标分为三类：减少 collective 调用、降低 profiler 记录的 collective 事件累计时长、观察端到端请求时间。三者不能互相替代：调用数减少不自动等于 HCCL 时间或请求延迟下降；HCCL 事件累计时间也可能重叠，不能当作墙钟时间或物理链路字节数。

## 当前实验与证据状态

### 实验 1：前缀缓存

已归档的 MindIE Service A/B 确认 10 个测量请求中有 9 个命中 256 个共享前缀 token。设备 1 的整段 profiler 窗口覆盖服务启动、预热和请求：AllReduce 调用数从 8,169 增至 8,320（+1.8%），AllReduce 事件累计时间从 2,780.039 ms 降至 1,973.172 ms（−29.0%）；四类 collective 事件时长之和约从 3,272.49 ms 降至 2,604.65 ms（−20.4%）。请求侧 TPOT 代理值基本持平（+0.4%）。这份证据支持“该窗口观测到事件累计时间下降”，不支持“通信次数减少”或“请求明显加速”。[实验记录与口径](experiments/experiment1-prefix-cache/history/20261128T110929Z/analysis.md)

### 实验 2：原生请求合批

最新归档运行是 2026-11-30 的五轮 ABBA 对照，torch_npu profiler 为每个请求、每个 rank 记录 trace。每 rank 对同等两请求工作量的 HCCL 调用中位数从 1,856 降至 928（−50%），逻辑载荷均为 25,115,648 B。每 rank 的逐对累计事件时长中位变化分别为 −78.4%（rank 0，9/10 对下降）和 −19.0%（rank 1，6/10 对下降）；但单独看两 arm 中位数，rank 1 从 713.239 升至 991.809 ms，受极端样本影响。两请求的 `PARunner.infer` 时间中位数从 38.281 s 降至 18.909 s（−50.6%），这是推理时间，不是通信时间。该轮确实采集了通信事件时间，但轮间波动很大，不能把有限样本描述成稳定或因果的通信时长下降。

最新运行的可复核摘要和逐配对指标保存在[本轮摘要](experiments/experiment2-collective-fusion/history/20261130T065028Z/run_summary.md)与[通信 CSV](experiments/experiment2-collective-fusion/history/20261130T065028Z/communication_summary.csv)。较早的同日三轮运行及 11 月 29 日历史运行分别归档在[三轮摘要](experiments/experiment2-collective-fusion/history/20261130T060238Z/run_summary.md)和[历史逐轮数据](experiments/experiment2-collective-fusion/history/20261129T141838Z/communication_summary.csv)。旧运行的逐对变化也很分散：11 月 29 日 rank 0、1 的六对样本中，batch 时长较低的分别为 3 对和 4 对。各轮分别分析，不跨运行合并。解读请看[实验 2 说明](experiments/experiment2-collective-fusion/README.md)。

### 实验 3：DAP 双微批预填充

历史 rank 0 的 collective 次数从 58 增至 116，逻辑载荷不变（5,974,016 B）；当前记录不支持通信开销下降。[逐轮数据](experiment3-dap-dual-microbatch/results/recorded_trace_summary.txt)

### 实验 4：分块归约图

历史 rank 0 两种模式均为 985 次、662,229,504 B，事件累计时长从 922.215 增至 1,130.221 ms；该运行没有观测到通信收益。[trace 摘要](experiment4-chunked-collective/results/recorded_trace_summary.txt)

### 实验 5：局部 MLP 重计算

归档的 MindIE 实测确认 R16 每 rank 每 decode token 的 AllReduce 从 56 次降至 40 次（−28.57%）。两个 rank 的设备侧累计区间都下降，host HCCL 调用区间反而上升；R16 TPOT 也增加。当前仓库的运行入口是 PyTorch/HCCL 重建实现，不能把它与归档的 MindIE profiler 时间混为同一次运行。[完整测量口径和代价](experiments/experiment5-local-mlp-recomputation/history/recorded_report_v2.md)

## 运行环境

采集入口为实验 1、2、5。共同目标环境是两张 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0 和 Qwen2.5-7B-Instruct FP16；各实验还会用到 ATB-Models、torch_npu 或 Transformers，具体以对应实验说明为准。实验 3、4 和补充测试是独立的历史/研究入口。

以下准备命令从仓库根目录运行。已有完整模型时可跳过下载。模型目录默认为 `models/Qwen2.5-7B-Instruct/`：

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
command -v msprof
npu-smi info
python3 -c 'import torch, torch_npu; print(torch.__version__, torch.npu.device_count())'
```

若下载到的是 BF16 checkpoint，需先转换权重；只改 `config.json` 不会转换张量。仓库脚本会创建独立的 FP16 副本，且拒绝覆盖已有目标目录：

```bash
python3 supplementary-parallel-strategy/prepare_fp16.py
export MODEL_DIR="$PWD/supplementary-parallel-strategy/model-fp16"
```

一次只运行一个双卡实验。采集脚本会把原始数据写入 `results/` 下带 UTC 时间码的目录。不要在采集中运行另一个实验。

## 实验 1 · 前缀缓存

在同一端口先后运行 baseline 和 prefix cache 服务配置。默认使用 10 条共享前缀请求，设备 1 profiler 窗口覆盖服务启动、预热和请求。

```bash
cd experiments/experiment1-prefix-cache
bash run_prefix_cache_ab.sh
cd ../..
```

采集完成后，使用运行脚本打印的结果路径调用导出脚本，再生成通信表与图：

```bash
bash tools/export_experiment1.sh results/experiment1-prefix-cache-时间码
python3 tools/plot.py experiment1
```

`plot.py` 会打印各 arm 的 HCCL 调用数、事件累计时长和相对变化，并写入 `resource/latest/` 与 `plots/`。导出仅适用于启用 profiler 的采集。

## 实验 2 · 原生请求合批

默认三轮 ABBA，每次比较两条请求分别执行与原生 batch=2；脚本核对生成文本和长度。profiler trace 按请求和 rank 配对。

```bash
cd experiments/experiment2-collective-fusion
ATB_PROFILING_ENABLE=1 bash run_qwen_batch_ab.sh
cd ../..
python3 tools/plot.py experiment2
```

终端摘要同时列出每 rank 的调用数、事件累计时间、逻辑载荷、ABBA 逐对变化和事件时长观测范围，并列两 rank 调用总数。图中的事件时间柱为各 arm 中位数，误差线展示该 arm 配对样本的最小值和最大值。事件累计时长是 trace 中 HCCL 事件 `dur` 的求和；可能重叠，不是设备墙钟耗时或物理链路流量。

## 实验 5 · 局部 MLP 重计算

该入口用 PyTorch/HCCL 重建 Baseline、V1、R4、R8、R16 五种配置，不等同于归档报告中的 MindIE Service 测量。需要 Transformers 4.46.3：

```bash
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
cd experiments/experiment5-local-mlp-recomputation
bash run_ab.sh --tokens 160
cd ../..
python3 tools/plot.py experiment5
```

图表和终端结果分别区分每 decode token 的结构计数/逻辑输入，与整段进程 profiler 的 HCCL 时间；整段窗口包含 prefill，不应和 decode-token 行直接比较。

## 输出和复核

```text
results/<experiment>-<UTC时间码>/   本机原始采集，默认不纳入版本控制
  run_metadata.txt                  软件包版本、ATB/仓库提交及采集参数
resource/latest/<experiment>.csv   最近一次提取的逐配置指标
plots/<experiment>.png             最近一次提取的图
plots/history/                      随仓库提供的历史结果预览
```

每个采集入口在成功且启用 profiler 后写入 `COMPLETE`。`tools/plot.py` 只选择带 `COMPLETE` 的最新时间码目录；历史归档可显式重绘：

```bash
python3 tools/plot.py experiment2 --history
```

结果中的“逻辑载荷”由 trace 的元素数和 dtype 推导，不是实测物理链路字节。事件累计时间是 profiler event duration 的总和，可能有并行重叠。各实验 README 和归档报告记录窗口边界、设备/Rank、请求数、缺失数据及历史版本；若记录之间口径不同，应分别引用，不合并平均。

## 其他材料

- [实验 1：脚本与结果细节](experiments/experiment1-prefix-cache/README.md)
- [实验 2：脚本与逐轮结果](experiments/experiment2-collective-fusion/README.md)
- [实验 5：重建入口与 MindIE 归档报告](experiments/experiment5-local-mlp-recomputation/README.md)
- [实验 3](experiment3-dap-dual-microbatch/README.md) · [实验 4](experiment4-chunked-collective/README.md)
- [补充测试与适用边界](appendix/README.md)
