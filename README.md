# Ascend MindIE 通信优化实验

## 简介

在双卡 Ascend 310P3 上运行 Qwen2.5-7B-Instruct FP16，比较五种方法对张量并行推理通信的影响。**三项实验观察到通信开销下降**：前缀缓存降低了服务窗口内的 HCCL 累计时间，原生 batch 将集合通信调用数减半，重计算同时降低了每个解码 token 的 AllReduce 次数、设备侧通信时间和逻辑输入量。

## 结果

历史实测使用双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0，张量并行度为 TP=2。表中箭头表示从基线切换到实验配置，通信时间为对应窗口内通信事件的累计时长。

### 已验证

| 实验与对照 | 集合通信次数 | 通信时间 | 通信数据量 |
|---|---:|---|---|
| 1 · 前缀缓存关闭 → 开启 | 8,919 → 9,075 | **3,272.487 → 2,604.650 ms（−20.4%）** | 未采集 |
| 2 · 两条请求逐条执行 → 原生 batch | **每 rank 1,856 → 928（−50%）** | rank 0：688.935 → 223.121 ms；rank 1：131.878 → 78.664 ms | 每 rank 的 trace 载荷均为 25,115,648 B |
| 5 · 重计算，Baseline → R16 | **每 token、每 rank 的 AllReduce 由 56 → 40（−28.57%）** | rank 0：2.099 → 1.084 ms/token；rank 1：2.402 → 1.341 ms/token | 每 token、每 rank 的 AllReduce 逻辑输入 **401,408 → 286,720 B（−28.57%）** |

**实验 1** 的 10 条请求中，9 条复用了 256 个前缀 token。时间窗口包含服务启动、预热和请求，AllReduce 累计时间下降 29.0%。[配置与请求记录](experiment1-prefix-cache/results/20261128T110929Z/analysis.md)

**实验 2** 采用 3 轮交错对照，表中时间为各 rank 的中位数。两条请求合批后输出文本与 token 数一致，相同载荷通过一半的调用完成。[逐轮通信汇总](experiment2-collective-fusion/results/20261129T141838Z/communication_summary.csv)

**实验 5** 在两个 rank 上分别计算前 16 层的完整 MLP，保留全部 28 次 Attention 归约和后 12 层的 MLP 归约。Batch=1，每次归约输入为 3,584 个 FP16 元素。表中次数按 159 个解码步折算，每个 rank 的实测总数由 **8,904 降至 6,360**；设备时间取前 128 个完整步。每步省去 112 KiB 逻辑输入，物理链路字节数未采集。代价为每 rank 增加 3,108 MiB 权重，平均 TPOT 从 51.482 升至 69.311 ms。[权重配置、质量对照与逐层记录](experiment5-local-mlp-recomputation/README.md)

### 未实现

DAP 双微批和分块归约图均已完成对照测试，两项在当前配置下均未实现预期的通信开销下降。

| 实验与对照 | 集合通信次数 | HCCL 累计时间 | trace 载荷 |
|---|---:|---:|---:|
| 3 · 标准 batch → DAP 双微批预填充 | 58 → 116 | 1.763 → 5.906 ms | 均为 5,974,016 B |
| 4 · 分块归约图 mode=0 → mode=1 | 985 → 985 | 922.215 → 1,130.221 ms | 均为 662,229,504 B |

实验 3 取 rank 0 的 5 次配对中位时间，双微批使相同载荷分两批通信。实验 4 取 rank 0 单次推理，分块后次数和载荷均持平，累计通信时间增加 22.56%。[实验 3 逐轮记录](experiment3-dap-dual-microbatch/results/recorded_trace_summary.txt) · [实验 4 分类型记录](experiment4-chunked-collective/results/recorded_trace_summary.txt)

[补充测试与观察](appendix/README.md)

## 启动方法

### 第一步：克隆仓库

在双卡 Ascend Linux 主机或开发容器中打开 Bash。

```bash
git clone https://github.com/aurora0543/ascend_npu_com.git
cd ascend_npu_com
```

### 第二步：选择并运行实验

先加载 CANN，设置本地 Qwen2.5-7B-Instruct FP16 权重目录，再确认两张卡可用。

```bash
export MODEL_DIR=/absolute/path/to/Qwen2.5-7B-Instruct
export ASCEND_RT_VISIBLE_DEVICES=0,1
source /usr/local/Ascend/cann-9.0.1/set_env.sh
npu-smi info
test -r "$MODEL_DIR/config.json" && python3 -c 'import torch, torch_npu; print(torch.__version__, torch.npu.device_count())'
```

按所选实验的说明准备依赖，再从仓库根目录运行对应命令。每次运行一项实验。

| 实验说明 | 运行命令 | 主要产物 |
|---|---|---|
| [1 · 前缀缓存](experiment1-prefix-cache/README.md) | `bash experiment1-prefix-cache/run_prefix_cache_ab.sh` | 请求 CSV、缓存日志、msprof 目录 |
| [2 · 原生请求合批](experiment2-collective-fusion/README.md) | `ATB_PROFILING_ENABLE=1 bash experiment2-collective-fusion/run_qwen_batch_ab.sh` | 请求对照日志、各 rank 的 trace 指标 CSV |
| [3 · DAP 双微批](experiment3-dap-dual-microbatch/README.md) | `bash experiment3-dap-dual-microbatch/run_ab.sh` | 两组配置、生成输出与 trace 指标 CSV |
| [4 · 分块归约图](experiment4-chunked-collective/README.md) | 首次运行 `bash experiment4-chunked-collective/build.sh`，执行构建输出的 `export BUILT_ATB_MODELS=...`，再运行 `bash experiment4-chunked-collective/run_model_chunk_ab.sh` | 两组建图日志、生成 ID 与 trace 指标 CSV |
| [5 · 重计算](experiment5-local-mlp-recomputation/README.md) | 按说明安装依赖后，运行 `bash experiment5-local-mlp-recomputation/run_ab.sh --tokens 160` | 五档配置、两个 rank 的归约次数、逻辑字节与生成 ID |

### 第三步：查看结果

打开终端打印的结果目录，按分实验说明检查实际执行路径和生成输出，再在同一 rank、相同工作量下对比通信指标。实验 5 的运行入口使用 PyTorch/HCCL 重建，MindIE 实测时间见历史归档。
