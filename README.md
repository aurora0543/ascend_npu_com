# Ascend MindIE 通信优化实验


项目当前状态、最终结果边界与全部交接入口见 [HANDOVER.md](HANDOVER.md)。本轮实验已停止，勿自动启动旧批量脚本。
本项目在双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0 和 Qwen2.5-7B-Instruct FP16 环境中记录大模型推理通信优化实验。正式编号实验共六项，主要报告实验 1、2、5；实验 3、6、4 的测量指标没有显示可用收益，或缺少足够的记录支持有效比较，因此只保留测试入口供复核。

新增独立的 **AIS-Bench 50 并发服务配置实验**：只验收首 token 时延（TTFT）、每 token 时延（TPOT）及联合达成率，包含单项、两两组合和正向组合复测。最新表格见根目录 [AIS_BENCH_50_REPORT.md](AIS_BENCH_50_REPORT.md)，复现入口及与旧实验的区别见[实验目录](experiments/ais-bench-50-config-ab/README.md)。

新增独立的 [显存优化实验](experiments/memory-optimization/README.md)：覆盖单卡 14B 容量验证、前缀缓存与调度 batch 实测，并记录 MindIE 3.1.0 下 KV 量化、PagedAttention、卸载和权重量化的真实配置边界及首轮结果。

## 主要实验

### 实验 1：前缀缓存

| 指标 | 关闭缓存 | 开启缓存 | 变化 |
|---|---:|---:|---:|
| HCCL 调用数（device 1） | 9,186 | 9,038.5 | −1.61% |
| HCCL 事件累计时间（ms） | 3,398.785 | 1,966.802 | −42.13% |
| 逻辑通信载荷（B） | 2,095,142,400 | 1,940,120,064 | −7.40% |
| TTFT 中位数（ms） | 138.110 | 97.939 | −29.08% |
| TPOT 中位数（ms） | 53.088 | 53.302 | +0.40% |
| 单请求耗时中位数（ms） | 924.612 | 898.882 | −2.78% |

[实验说明与运行入口](experiments/experiment1-prefix-cache/README.md)

### 实验 2：请求合批

| 指标 | 分开执行 | 合批执行 | 变化 |
|---|---:|---:|---:|
| HCCL 调用数（每 rank / 两请求） | 1,856 | 928 | −50.00% |
| 逻辑载荷（B） | 25,115,648 | 25,115,648 | 0% |
| 两请求推理耗时中位数（s） | 38.281 | 18.909 | −50.6% |

该值来自 2026-11-30 五轮、每组 10 次调用的测量；合批在 10 对配对样本中均较快。通信事件时间波动较大，详见[逐轮报告](experiments/experiment2-collective-fusion/history/20261130T065028Z/run_summary.md)和[实验运行说明](experiments/experiment2-collective-fusion/README.md)。

### 实验 5：局部 MLP 重计算

| 配置 | AllReduce / 步 / rank | 逻辑载荷（B/步） | rank 0 采样事件（ms） | rank 1 采样事件（ms） | 前向步骤累计（s） |
|---|---:|---:|---:|---:|---:|
| Baseline | 56 | 401,408 | 21.108 | 37.344 | 26.862 |
| V1（2 层） | 54 | 387,072 | 69.256 | 14.414 | 28.185 |
| R4（4 层） | 52 | 372,736 | 22.583 | 14.636 | 29.682 |
| R8（8 层） | 48 | 344,064 | 48.388 | 38.933 | 32.372 |
| R16（16 层） | 40 | 286,720 | 56.131 | 42.460 | 37.730 |

数据来自单轮、固定提示词、160-token 的质量和链路验收；采样通信窗口覆盖前 16 个 decode 步。R16 的调用数和逻辑载荷减少 28.57%，但采样通信事件时间没有下降，前向步骤累计时间也增加。这项实验作为主要考察内容保留，不能把通信量减少等同于端到端性能提升。[验收报告](experiments/experiment5-local-mlp-recomputation/history/20261130T115912Z/run_summary.md) · [运行说明](experiments/experiment5-local-mlp-recomputation/README.md)

## 其他实验与测试入口

以下三项有代码或测试接口，但现有测量没有得到可用的优化结果；若只复现主要实验，通常无需运行它们。

- [实验 3：通信与计算重叠（DAP 双微批预填充）](experiments/experiment3-dap-dual-microbatch/README.md)：collective 调用数从 58 增至 116，逻辑载荷不变，推理耗时从 5.911 s 增至 6.946 s。
- [实验 6：异步传输与双缓冲](experiments/experiment6-async-write-double-buffer/README.md)：AllReduce/AllGather 调用数不变，HCCS 数据量从 4.658 增至 4.665 MB，双缓冲耗时增加约 4.5%；逐次日志和完整环境记录缺失。目录提供通用 A/B 命令收集器，不含异步/双缓冲实现或开关，需由用户提供两组启动命令。
- [实验 4：分块通信](experiments/experiment4-chunked-collective/README.md)：单次 16-token 对照中，通信调用数和逻辑载荷不变，HCCL 事件时间增加 22.56%，TTFT 增加 25.05%。

## 其他探索与测试边界

面向 34 并发、以 AIS-Bench 请求时延验收的链路瓶颈实验规划见 [AIS-Bench 通信瓶颈验证方案](experiments/ais-bench-network-bottleneck-plan.md)。方案包含逐项筛选与全量组合两种路径，并要求先确认双卡流量确实经过受限的 10GbE 网卡。

除上述六项编号实验外，项目还记录了若干探索方向，但它们没有形成有效、可重复的性能对照，不应视作已完成的优化实验：

附录另有 FlashComm 补充实验记录和运行脚本，不属于六项编号实验；其单次长预填充记录中 HCCL 事件时间下降，但调用数和 HCCS 数据量增加、端到端时间变长，完整数据见[附录](appendix/README.md)。

- 小消息零拷贝：目录有 `ZERO_COPY` 开关和 `hccl_test` 脚本，但历史零拷贝运行在 DDR 预留阶段失败，通信没有启动，因此没有可用的 A/B 指标。
- 集合通信算法与 HCCL buffer：记录中的配置两组都走 Ring 算法和自分配通信域，没有形成不同执行路径；没有可用的算法或 buffer 对照入口。
- rank 拓扑放置：两个逻辑设备报告相同 PCI 地址，无法验证近端与远端放置差异，也没有能控制物理拓扑的测试接口。
- PP、EP 与层切分：初始化、设备数或显存条件受限；仓库只有 TP=2 基线脚本，没有这些并行策略的可运行 A/B 接口。

这些探索的边界和历史记录见[附录](appendix/README.md)。补充目录中的脚本只覆盖小消息 AllReduce 开关测试和 TP=2 基线，不实现上述缺失的算法、拓扑或 PP/EP 对照。

## 环境准备

### 1. 平台与软件条件

实验基于双卡 Ascend 310P3，使用 CANN 9.0.1、MindIE 3.1.0、ATB-Models，以及与其匹配的 PyTorch/torch_npu。实验 4 还需要 Git、CMake 和 C++ 编译工具。运行前确认两张卡可见，并已安装 MindIE Service、MindIE-LLM 和 `msprof`。模型使用 Qwen2.5-7B-Instruct FP16。

### 2. 克隆仓库

```bash
git clone https://github.com/aurora0543/ascend_npu_com.git
cd ascend_npu_com
```

### 3. 安装 Python 依赖

请先激活与 Ascend 软件栈匹配的 Python 环境，再安装实验所需依赖：

```bash
python3 -m pip install modelscope safetensors 'transformers==4.46.3' accelerate 'matplotlib>=3.6'
```

### 4. 下载模型

```bash
modelscope download --model qwen/Qwen2.5-7B-Instruct --local_dir models/Qwen2.5-7B-Instruct
```

### 5. 设置环境变量并加载 Ascend 环境

默认安装路径由 [tools/setup_env.sh](tools/setup_env.sh) 提供。若软件安装在非默认路径，可先设置对应变量覆盖默认值；常用变量如下：

```bash
export MODEL_DIR="$PWD/models/Qwen2.5-7B-Instruct"
export ASCEND_RT_VISIBLE_DEVICES=0,1
# 可选：按本机安装位置覆盖默认路径
# export CANN_ENV=/path/to/cann/set_env.sh
# export ATB_ENV=/path/to/nnal/atb/set_env.sh
# export ATB_ROOT=/path/to/atb-models
# export MINDIE_SERVICE_ROOT=/path/to/mindie-service
# export MINDIE_LLM_ROOT=/path/to/mindie-llm
source tools/setup_env.sh
```

## 一键运行主要实验

`tools/run_all.sh` 默认依次运行主要实验 1、2、5：

```bash
bash tools/run_all.sh
```

也可以只运行其中部分实验，例如：

```bash
bash tools/run_all.sh --only 1,2,5
```

## 单项实验运行脚本

下表从仓库根目录执行。实验 1、2、5 是主要实验；实验 3、6、4 的当前结果没有显示可用收益，通常无需重复运行。

| 编号与实验 | 运行命令及附加配置 |
|---|---|
| 实验 1：前缀缓存 | `bash experiments/experiment1-prefix-cache/run_prefix_cache_ab.sh` |
| 实验 2：请求合批 | `ATB_PROFILING_ENABLE=1 bash experiments/experiment2-collective-fusion/run_qwen_batch_ab.sh` |
| 实验 5：局部 MLP 重计算 | `python3 -m pip install 'transformers==4.46.3' accelerate safetensors`，然后运行 `bash experiments/experiment5-local-mlp-recomputation/run_ab.sh --tokens 160` |
| 实验 3：通信与计算重叠（DAP 双微批预填充） | `bash experiments/experiment3-dap-dual-microbatch/run_ab.sh` |
| 实验 6：异步传输与双缓冲 | 设置 `BASELINE_CMD` 和 `VARIANT_CMD` 后运行 `bash experiments/experiment6-async-write-double-buffer/run_ab.sh`；具体格式见[实验 6 说明](experiments/experiment6-async-write-double-buffer/README.md)。 |
| 实验 4：分块通信 | 先运行 `bash experiments/experiment4-chunked-collective/build.sh`，将构建输出设为 `BUILT_ATB_MODELS`，再运行 `bash experiments/experiment4-chunked-collective/run_model_chunk_ab.sh`。 |

各实验的完整参数和结果校验方式见对应目录 README。采集结果默认写入根目录 `results/`，每次运行生成独立目录及 `run_metadata.txt`；分析结果包括 CSV 和图表。`COMPLETE` 表示采集或分析完成。HCCL 事件累计时间是 profiler 事件 duration 之和；逻辑载荷按 collective 输入元素和 dtype 计算，两者分别描述事件与逻辑数据量。
