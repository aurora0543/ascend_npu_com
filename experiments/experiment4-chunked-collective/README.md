# 实验 4：分块通信

## 简介

本实验在注意力输出投影上比较常规通信与 split/reduce/reduce/concat 分块通信，使用同一模型和请求，各生成 16 个 token。

## 实验结果

| 指标（rank 0） | 未分块 | 分块 | 变化 |
|---|---:|---:|---:|
| 通信调用数 | 985 | 985 | 不变 |
| 逻辑载荷 | 662,229,504 B | 662,229,504 B | 不变 |
| HCCL 事件累计时间 | 922.215 ms | 1,130.221 ms | +22.56% |
| TTFT | 459.036 ms | 574.035 ms | +25.05% |

两组输出 token ID 一致。这次测试中分块配置的通信累计时间和 TTFT 均增加。

trace 分项为 AllGather 32 次、AllGatherv 57 次、ReduceScatterv 56 次、AllReduce 840 次。原始记录：[trace 摘要](results/recorded_trace_summary.txt)、[生成校验](results/recorded_generation_summary.txt)。

## 配置与运行

需要与 MindIE 3.1.0 匹配的 CANN/ATB 开发库、ATB-Models、PyTorch/torch_npu、Git、CMake 和 C++ 编译器。设置模型目录后构建补丁库并运行：

```bash
export MODEL_DIR=/absolute/path/to/Qwen2.5-7B-Instruct
bash build.sh
# 使用构建结束时打印的 BUILT_ATB_MODELS 路径
export BUILT_ATB_MODELS=/absolute/build/path/examples/atb_models/output/atb_models
bash run_model_chunk_ab.sh
```

脚本分别运行 `QWEN_TP_CHUNK2=0` 和 `1`，采集 rank trace 并核对建图标记及生成 token。成功结果写入根目录 `results/`。

## 其他信息

通信时间为 ProfilerLevel0 trace 中 HCCL 事件 duration 之和；逻辑载荷按 collective 输入元素数和 dtype 计算。该历史对照每种模式各运行一次。更多构建细节见脚本及随附补丁。
