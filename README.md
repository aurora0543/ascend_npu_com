# Ascend MindIE 通信优化实验

## 简介

本项目在双卡 Ascend 310P3 上对大模型推理中的通信优化进行实测，覆盖前缀缓存、请求合批、DAP 双微批、分块通信、局部 MLP 重计算及异步写入/双缓冲。主要环境为 CANN 9.0.1、MindIE 3.1.0 和 Qwen2.5-7B-Instruct FP16。

## 实验结果

### 实验 1：前缀缓存

| 指标 | 关闭缓存 | 开启缓存 | 变化 |
|---|---:|---:|---:|
| HCCL 调用数（device 1） | 9,186 | 9,038.5 | −1.61% |
| HCCL 事件累计时间（ms） | 3,398.785 | 1,966.802 | −42.13% |
| 逻辑通信载荷（B） | 2,095,142,400 | 1,940,120,064 | −7.40% |
| TTFT 中位数（ms） | 138.110 | 97.939 | −29.08% |
| TPOT 中位数（ms） | 53.088 | 53.302 | +0.40% |
| 单请求耗时中位数（ms） | 924.612 | 898.882 | −2.78% |

[本轮数据](experiments/experiment1-prefix-cache/history/20261130T091135Z/run_summary.md)

### 实验 2：请求合批

| 指标 | 分开执行 | 合批执行 | 变化 |
|---|---:|---:|---:|
| HCCL 调用数（每 rank / 两请求） | 1,856 | 928 | −50.00% |
| 逻辑载荷（B） | 25,115,648 | 25,115,648 | 0% |
| 两请求推理耗时中位数（s） | 38.574 | 19.252 | −50.09% |

[逐轮结果](experiments/experiment2-collective-fusion/README.md)

### 实验 3：DAP 双微批预填充

| 指标 | 标准批处理 | DAP | 变化 |
|---|---:|---:|---:|
| collective 调用数 | 58 | 116 | +100.00% |
| 逻辑载荷（B） | 5,974,016 | 5,974,016 | 0% |
| 推理耗时中位数（s） | 5.911 | 6.946 | +17.51% |

[逐轮数据](experiments/experiment3-dap-dual-microbatch/results/recorded_trace_summary.txt)

### 实验 4：分块通信

| 指标（rank 0） | 未分块 | 分块 | 变化 |
|---|---:|---:|---:|
| 通信调用数 | 985 | 985 | 0% |
| 逻辑载荷（B） | 662,229,504 | 662,229,504 | 0% |
| 通信事件累计时间（ms） | 922.215 | 1,130.221 | +22.56% |
| TTFT（ms） | 459.036 | 574.035 | +25.05% |

两组均生成 16 个 token，token ID 一致。[实验说明](experiments/experiment4-chunked-collective/README.md)

### 实验 5：局部 MLP 重计算

| 配置 | AllReduce / token / rank | 通信载荷（B） | 前向耗时（s） | 平均 Decode 步耗时（ms） |
|---|---:|---:|---:|---:|
| Baseline | 56 | 401,408 | 26.952 | 167.100 |
| V1（2 层） | 54 | 387,072 | 28.375 | 175.842 |
| R4（4 层） | 52 | 372,736 | 29.716 | 184.268 |
| R8（8 层） | 48 | 344,064 | 32.592 | 202.270 |
| R16（16 层） | 40 | 286,720 | 37.703 | 234.361 |

本轮各配置 160-token 输出均与 Baseline 一致。[验收报告](experiments/experiment5-local-mlp-recomputation/history/20261130T115912Z/run_summary.md)

### 实验 6：异步写入与双缓冲

| 指标 | 基准 | 对照 | 结果 |
|---|---:|---:|---:|
| AllReduce | 224 次 | 224 次 | 不变 |
| AllGather | 8 次 | 8 次 | 不变 |
| HCCS 数据量 | 4.658 MB | 4.665 MB | +0.007 MB |
| 双缓冲耗时 | — | — | 增加约 4.5% |

[实验记录](experiments/experiment6-async-write-double-buffer/README.md)

### 补充实验：FlashComm

长预填充单次 rank 1 trace 中，HCCL 事件时间从 160.912 降至 63.471 ms；调用数从 232 增至 289，端到端耗时从 8.962 增至 9.787 s。[实验说明](experiments/flashcomm/README.md)

## 配置与运行

运行环境需要双卡 Ascend、CANN 9.0.1、MindIE 3.1.0、ATB-Models、配套 torch/torch_npu 和 C++ 构建工具。实验模型为 Qwen2.5-7B-Instruct FP16。

```bash
python3 -m pip install modelscope safetensors 'transformers==4.46.3' accelerate 'matplotlib>=3.6'
modelscope download --model qwen/Qwen2.5-7B-Instruct --local_dir models/Qwen2.5-7B-Instruct
export MODEL_DIR="$PWD/models/Qwen2.5-7B-Instruct"
source tools/setup_env.sh
bash tools/run_all.sh
```

`run_all.sh` 运行实验 1–5 和 FlashComm。可用 `--only` 选择实验，例如：

```bash
bash tools/run_all.sh --only 1,2,3,5
```

实验 4 需先构建补丁库，实验 6 为历史对照记录。单项运行方式见各实验目录 README：

- [实验 1：前缀缓存](experiments/experiment1-prefix-cache/README.md)
- [实验 2：请求合批](experiments/experiment2-collective-fusion/README.md)
- [实验 3：DAP 双微批](experiments/experiment3-dap-dual-microbatch/README.md)
- [实验 4：分块通信](experiments/experiment4-chunked-collective/README.md)
- [实验 5：局部 MLP 重计算](experiments/experiment5-local-mlp-recomputation/README.md)
- [实验 6：异步写入与双缓冲](experiments/experiment6-async-write-double-buffer/README.md)
- [FlashComm](experiments/flashcomm/README.md)

## 其他信息

采集结果默认写入根目录 `results/`，每次运行生成独立目录及 `run_metadata.txt`。分析文件位于 `analysis/`，包括 CSV 和图表。`COMPLETE` 表示采集或分析完成。

HCCL 事件累计时间是 profiler 事件 duration 之和；逻辑载荷按 collective 输入元素和 dtype 计算。两者分别用于描述事件与逻辑数据量。

历史实验归档及补充说明见 [附录](appendix/README.md)。
