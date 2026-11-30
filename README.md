# Ascend MindIE 通信优化实验

## 从零跑完实验 1–5 和 FlashComm

在已安装 CANN 9.0.1、MindIE 3.1.0、ATB-Models、配套 torch/torch_npu 和 C++ 构建工具的双卡 310P3 Linux 开发容器中执行。首次下载模型和构建实验 4 需要网络。

```bash
git clone https://github.com/aurora0543/ascend_npu_com.git
cd ascend_npu_com
python3 -m pip install modelscope safetensors 'transformers==4.46.3' accelerate 'matplotlib>=3.6'
modelscope download --model qwen/Qwen2.5-7B-Instruct --local_dir models/Qwen2.5-7B-Instruct
bash tools/run_all.sh
```

已有仓库和真实 FP16 模型时，在仓库根目录设置 `MODEL_DIR` 后直接执行最后一行。总脚本加载环境、检查设备，按需把默认目录中的 BF16 模型转换为独立 FP16 副本，顺序跑六组对照，自动构建实验 4、导出实验 1 数据并逐项绘图。终端会打印本次 `results/suite-*` 目录，内含日志、汇总和逐样本 CSV、PNG。出现错误时停止；全部成功后写入该目录的 `COMPLETE`。


这个仓库包含双卡 Ascend 上的若干推理通信对照。实验目标分为三类：减少 collective 调用、降低 profiler 记录的 collective 事件累计时长、观察端到端请求时间。三者不能互相替代：调用数减少不自动等于 HCCL 时间或请求延迟下降；HCCL 事件累计时间也可能重叠，不能当作墙钟时间或物理链路字节数。

## 当前实验与证据状态

### 实验 1：前缀缓存

已重新完成一轮 ABBA（两个配对），采集、shell 导出、终端指标、CSV 和图均已验证。设备 1 完整服务窗口 HCCL 调用中位数 9,078 → 8,920，累计事件时长 3,492.330 → 2,038.880 ms。窗口包含启动、就绪探测、预热和请求；单轮只用于链路验收。[本轮报告与逐对数据](experiments/experiment1-prefix-cache/history/20261130T091135Z/run_summary.md)

### 实验 2：原生请求合批

最新归档运行是 2026-11-30 的五轮 ABBA 对照，torch_npu profiler 为每个请求、每个 rank 记录 trace。每 rank 对同等两请求工作量的 HCCL 调用中位数从 1,856 降至 928（−50%），逻辑载荷均为 25,115,648 B。每 rank 的逐对累计事件时长中位变化分别为 −78.4%（rank 0，9/10 对下降）和 −19.0%（rank 1，6/10 对下降）；但单独看两 arm 中位数，rank 1 从 713.239 升至 991.809 ms，受极端样本影响。两请求的 `PARunner.infer` 时间中位数从 38.281 s 降至 18.909 s（−50.6%），这是推理时间，不是通信时间。该轮确实采集了通信事件时间，但轮间波动很大，不能把有限样本描述成稳定或因果的通信时长下降。

最新运行的可复核摘要和逐配对指标保存在[本轮摘要](experiments/experiment2-collective-fusion/history/20261130T065028Z/run_summary.md)与[通信 CSV](experiments/experiment2-collective-fusion/history/20261130T065028Z/communication_summary.csv)。较早的同日三轮运行及 11 月 29 日历史运行分别归档在[三轮摘要](experiments/experiment2-collective-fusion/history/20261130T060238Z/run_summary.md)和[历史逐轮数据](experiments/experiment2-collective-fusion/history/20261129T141838Z/communication_summary.csv)。旧运行的逐对变化也很分散：11 月 29 日 rank 0、1 的六对样本中，batch 时长较低的分别为 3 对和 4 对。各轮分别分析，不跨运行合并。解读请看[实验 2 说明](experiments/experiment2-collective-fusion/README.md)。

### 实验 3：DAP 双微批预填充

历史 rank 0 的 collective 次数从 58 增至 116，逻辑载荷不变（5,974,016 B）；当前记录不支持通信开销下降。[逐轮数据](experiment3-dap-dual-microbatch/results/recorded_trace_summary.txt)

### 实验 4：分块归约图

历史 rank 0 两种模式均为 985 次、662,229,504 B，事件累计时长从 922.215 增至 1,130.221 ms；该运行没有观测到通信收益。[trace 摘要](experiment4-chunked-collective/results/recorded_trace_summary.txt)

### 实验 5：局部 MLP 重计算

当前入口五配置重测已通过验收：双 rank 全部 160-token 输出与 Baseline 一致，通信事件计数完整，进程正常退出，采集→终端指标→CSV→图均成功。R16 每步每 rank AllReduce 从 56 减至 40（−28.57%），但本轮通信事件累计时长没有下降，前向步骤累计时间从约 26.9 秒增至 37.7 秒。[最终验收报告](experiments/experiment5-local-mlp-recomputation/history/20261130T115912Z/run_summary.md)

### 补充实验 FlashComm

Excel 中的“通信与计算融合”对应 [FlashComm 长输入预填充对照](experiments/flashcomm/README.md)。实验 2 的主表对应请求合批。

## 运行环境

五项实验和 FlashComm 都有独立采集入口。共同目标环境是两张 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0 和 Qwen2.5-7B-Instruct FP16；各实验还会用到 ATB-Models、torch_npu 或 Transformers，具体以对应实验说明为准。实验 4 还需要与安装版匹配的 C++ 构建环境。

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
```

若下载到的是 BF16 checkpoint，需先转换权重；只改 `config.json` 不会转换张量。仓库脚本会创建独立的 FP16 副本，且拒绝覆盖已有目标目录：

```bash
python3 supplementary-parallel-strategy/prepare_fp16.py
export MODEL_DIR="$PWD/supplementary-parallel-strategy/model-fp16"
```

选定 FP16 目录后从仓库根目录执行 `bash tools/check_ascend.sh` 检查命令、分片完整性和可见设备数量，再查看 npu-smi 输出确认设备空闲。实验 1 另外需要 msprof，实验 4 另外需要打过补丁的库。

一次只运行一个双卡实验。采集脚本会把原始数据写入 `results/` 下带 UTC 时间码的目录。不要在采集中运行另一个实验。

### 运行保护与额外指标

实验入口默认整项限时 7200 秒，可通过 `RUN_TIMEOUT_SECONDS` 修改。同一工作副本内的实验共享运行锁。结果卷可用空间低于 `MIN_RESULTS_FREE_MIB`（默认 1024 MiB）时停止采集。退出码 124 表示超时，75 表示该工作副本已有任务，73 表示空间不足。实验 1 默认仅清理本轮识别出的后端。独占容器需要清扫历史遗留的 MindIE 共享内存文件时，可设置 `CLEANUP_STALE_MINDIE_SHM=1`。

实验 1 保存设备占用快照。实验 2 记录每轮及每 rank 的 PyTorch 分配器峰值和耗时。实验 5 的 rank JSON 增加解码步平均耗时与解码期分配器峰值。设备占用快照覆盖整卡，分配器峰值只统计 PyTorch 分配。

## 实验 1 · 前缀缓存

在同一端口按一轮 ABBA 运行 baseline 和 prefix cache 服务配置。每次默认使用 10 条共享前缀请求；设备 1 profiler 窗口覆盖服务启动、预热和请求。

```bash
bash experiments/experiment1-prefix-cache/run_prefix_cache_ab.sh
```

采集完成后，使用运行脚本打印的结果路径调用导出脚本，再生成通信表与图：

```bash
run="results/experiment1-prefix-cache-时间码"
bash tools/export_experiment1.sh "$run"
python3 tools/plot.py experiment1 --run "$run"
```

`plot.py` 会打印各 arm 的 HCCL 调用数、事件累计时长和相对变化，并写入 `resource/latest/` 与 `plots/`。导出仅适用于启用 profiler 的采集。

## 实验 2 · 原生请求合批

默认五轮 ABBA，每次比较两条请求分别执行与原生 batch=2；脚本核对生成文本和长度。profiler trace 按请求和 rank 配对。

```bash
ATB_PROFILING_ENABLE=1 bash experiments/experiment2-collective-fusion/run_qwen_batch_ab.sh
python3 tools/plot.py experiment2
```

终端摘要同时列出每 rank 的调用数、事件累计时间、逻辑载荷、ABBA 逐对变化和事件时长观测范围，并列两 rank 调用总数。图中的事件时间柱为各 arm 中位数，误差线展示该 arm 配对样本的最小值和最大值。事件累计时长是 trace 中 HCCL 事件 `dur` 的求和；可能重叠，不是设备墙钟耗时或物理链路流量。

## 实验 3 · DAP 双微批

```bash
bash experiment3-dap-dual-microbatch/run_ab.sh
python3 tools/plot.py experiment3
```

每组保存五份逐 rank 请求 trace、逐请求 `trace_metrics.csv` 和生成结果。绘图按 rank 取五次样本中位数。[配置与验收条件](experiment3-dap-dual-microbatch/README.md)

## 实验 4 · 分块归约

```bash
bash experiment4-chunked-collective/build.sh
# 使用构建结束打印的 export BUILT_ATB_MODELS=... 命令
bash experiment4-chunked-collective/run_model_chunk_ab.sh
python3 tools/plot.py experiment4
```

两种配置各采集一次逐 rank trace。脚本核对建图标记和生成 token 后写入 `COMPLETE`。[构建依赖与故障排查](experiment4-chunked-collective/README.md)

## 实验 5 · 局部 MLP 重计算

该入口用 PyTorch/HCCL 重建 Baseline、V1、R4、R8、R16 五种配置，每个配置按一轮平衡顺序运行；此轮用于链路验收，不代表重复性测量。需要 Transformers 4.46.3：

```bash
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
bash experiments/experiment5-local-mlp-recomputation/run_ab.sh --tokens 160
python3 tools/plot.py experiment5
```

完整生成 160 token；图表和终端区分全部 decode 步的结构计数与前 16 个 decode 步的 profiler 通信事件累计时长。采集由每 rank 的 torch_npu profiler 自动导出；单配置默认最多 300 秒，超时停止。

## 补充实验 · FlashComm

```bash
bash experiments/flashcomm/run_ab.sh
python3 tools/plot.py flashcomm
```

每种配置预热后采一条长输入，检查启用状态、生成结果和两卡 trace。[运行要求](experiments/flashcomm/README.md)

## 输出和复核

```text
results/<experiment>-<UTC时间码>/   本机原始采集，默认不纳入版本控制
  run_metadata.txt                  软件包版本、ATB/仓库提交及采集参数
resource/latest/<experiment>.csv   最近一次提取的逐配置指标
plots/<experiment>.png             最近一次提取的图
plots/history/                      仅保留实验 2 的历史预览
```

采集和验收通过后写入 `COMPLETE`。实验 1、2 关闭 profiler 时仅保留请求数据。`tools/plot.py` 只选择带 `COMPLETE` 的最新时间码目录；同时有多轮时，可用 `--run /绝对路径` 指定已完成的原始数据目录，或用 `--output-dir /绝对路径` 将 CSV 和 PNG 写到同一目录。实验 1 先导出所选轮次的原始 profiler 数据。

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
| 缺 trace、数据库或 COMPLETE | 确认命令退出码和 profiler 开关。实验 1 在原始采集所在机器执行导出，单个导出默认 600 秒，可用 `EXPORT_TIMEOUT_SECONDS` 调整。其他实验需要将每个 rank 的 trace 一并复制。 |
| 输出或 FlashComm 状态校验失败 | 查看该组日志和生成记录。失败轮次保留用于定位，重新采集前核对模型、图配置和补丁。 |

## 其他材料

- [实验 1：脚本与结果细节](experiments/experiment1-prefix-cache/README.md)
- [实验 2：脚本与逐轮结果](experiments/experiment2-collective-fusion/README.md)
- [实验 5：重建入口与重新采集结果](experiments/experiment5-local-mlp-recomputation/README.md)
- [实验 3](experiment3-dap-dual-microbatch/README.md) · [实验 4](experiment4-chunked-collective/README.md)
- [补充测试与适用边界](appendix/README.md)
