# Ascend MindIE 通信优化实验

## 上云运行

当前采集入口为实验 1、2、5，使用双卡 Ascend 310P3、MindIE 3.1.0、CANN 9.0.1 和 Qwen2.5-7B-Instruct FP16。实验 3、4 与补充测试保留供查阅。

### 1. 从魔塔下载模型并设置精度

在云端 MindIE 容器的 Bash 中，从仓库根目录执行。模型目录为项目下的 `models/Qwen2.5-7B-Instruct/`。已有模型可直接从修改配置开始。[魔塔 Qwen 下载说明](https://www.modelscope.cn/posts/402)

```bash
export REPO="$PWD"
mkdir -p "$REPO/models"
python3 -m pip install modelscope
modelscope download --model qwen/Qwen2.5-7B-Instruct \
  --local_dir "$REPO/models/Qwen2.5-7B-Instruct"
```

在原目录的 `config.json` 中将 `torch_dtype` 设置为 `float16`（FP16）。

```bash
python3 - "$REPO/models/Qwen2.5-7B-Instruct/config.json" <<'PY_CONFIG'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
config = json.loads(path.read_text())
config["torch_dtype"] = "float16"
path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
PY_CONFIG
```

这个操作只修改配置中的精度声明。实验 1 启动前还会检查 safetensors 张量的实际精度，已有 FP16 权重才能通过该检查。

### 2. 加载运行环境

继续在同一个 Bash 中执行。环境脚本加载 CANN、ATB、ATB-Models、MindIE Service，并设置 MindIE LLM 的 Python 和动态库路径。

```bash
export MODEL_DIR="$REPO/models/Qwen2.5-7B-Instruct"
export ASCEND_RT_VISIBLE_DEVICES=0,1
source tools/setup_env.sh
command -v msprof && npu-smi info
python3 -c 'import torch, torch_npu; print(torch.__version__, torch.npu.device_count())'
```

实验 5 使用 Transformers 4.46.3 的 eager attention，需安装对应依赖。绘图使用 matplotlib，可在复制回原始结果后于本机执行。

```bash
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
python3 -m pip install 'matplotlib>=3.6'
```

### 3. 进入所选实验目录采集

每次运行一项，保持两卡空闲。脚本打印本轮原始结果的绝对路径。时间码采用 UTC，格式为 YYYYMMDDTHHMMSSZ。完成对照后写入 COMPLETE 标记。

| 场景 | 在上述 Bash 中执行 | 原始文件与测量窗口 |
|---|---|---|
| 1 前缀缓存 | `cd "$REPO/experiments/experiment1-prefix-cache" && bash run_prefix_cache_ab.sh` | 两组服务配置、请求 CSV、服务日志及 msprof 目录。设备 1 的 HCCL 汇总覆盖启动、预热及请求。 |
| 2 原生合批 | `cd "$REPO/experiments/experiment2-collective-fusion" && bash run_qwen_batch_ab.sh` | run.log 和 torch_npu profiler 的逐 rank 请求 trace。每轮比较相同的两条请求，默认三轮 ABBA。 |
| 5 局部重计算 | `cd "$REPO/experiments/experiment5-local-mlp-recomputation" && bash run_ab.sh --tokens 160` | 五种复制层数，每组含两个 rank 的解码计数 JSON 及整次进程的 msprof 数据。当前实现使用 PyTorch/HCCL。 |

### 4. 提取表格并绘图

从根目录执行对应的一行。程序选取该实验时间码最新且已完成采集的目录，打印原始输入、CSV 和 PNG 的绝对路径。重复提取会更新同一实验的表和图。

```bash
cd "$REPO"
python3 tools/process_run.py experiment1
python3 tools/process_run.py experiment2
python3 tools/process_run.py experiment5
```

| 位置 | 内容 |
|---|---|
| `results/<实验名>-<时间码>/` | 每轮独立保存的原始采集 |
| `resource/latest/<实验名>.csv` | 本轮各配置、设备、统计窗口、调用次数、事件累计时间（ms）、逻辑输入量（B）及来源目录 |
| `plots/<实验名>.png` | 同一统计窗口内的配置对照图 |
| `plots/history/` | 随仓库提供的历史实测预览：[前缀缓存](plots/history/experiment1.png) · [原生合批](plots/history/experiment2.png) · [MindIE 局部重计算](plots/history/experiment5.png) |

可以用 `python3 tools/process_run.py experiment2 --history` 从历史实测归档重新生成预览图。将实验编号替换为 1 或 5 可重绘对应图。

表中空值表示该窗口未采集该指标。实验 2 对每个 rank 的两次逐条推理求和，与一次 batch 推理配对，再取各组中位数。实验 5 将解码调用数和逻辑字节除以实际 decode 步数，整次进程的 HCCL 次数和时间另列。事件累计时间可包含重叠，物理链路流量需另行测量。

若提取器提示缺少 hccl_single_device.db，在目标机对提示目录中的每个 PROF_* 目录执行 `msprof --export=on --output=/绝对路径/PROF_目录` 后重新提取。实验 1 若设置 PROFILE=0、实验 2 若设置 ATB_PROFILING_ENABLE=0，仅保留请求结果，通信图表需要重新开启采集。

## 历史结果

历史实测使用双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0，张量并行度为 TP=2。表中箭头表示从基线切换到实验配置，通信时间为对应窗口内通信事件的累计时长。

### 已验证

| 实验与对照 | 集合通信次数 | 通信时间 | 通信数据量 |
|---|---:|---|---|
| 1 · 前缀缓存关闭 → 开启 | 8,919 → 9,075 | **3,272.487 → 2,604.650 ms（−20.4%）** | 未采集 |
| 2 · 两条请求逐条执行 → 原生 batch | **每 rank 1,856 → 928（−50%）** | rank 0：688.935 → 223.121 ms；rank 1：131.878 → 78.664 ms | 每 rank 的 trace 载荷均为 25,115,648 B |
| 5 · 重计算，Baseline → R16 | **每 token、每 rank 的 AllReduce 由 56 → 40（−28.57%）** | rank 0：2.099 → 1.084 ms/token；rank 1：2.402 → 1.341 ms/token | 每 token、每 rank 的 AllReduce 逻辑输入 **401,408 → 286,720 B（−28.57%）** |

**实验 1** 的 10 条请求中，9 条复用了 256 个前缀 token。时间窗口包含服务启动、预热和请求，AllReduce 累计时间下降 29.0%。[配置与请求记录](experiments/experiment1-prefix-cache/history/20261128T110929Z/analysis.md)

**实验 2** 采用 3 轮交错对照，表中时间为各 rank 的中位数。两条请求合批后输出文本与 token 数一致，相同载荷通过一半的调用完成。[逐轮通信汇总](experiments/experiment2-collective-fusion/history/20261129T141838Z/communication_summary.csv)

**实验 5** 在两个 rank 上分别计算前 16 层的完整 MLP，保留全部 28 次 Attention 归约和后 12 层的 MLP 归约。Batch=1，每次归约输入为 3,584 个 FP16 元素。表中次数按 159 个解码步折算，每个 rank 的实测总数由 **8,904 降至 6,360**；设备时间取前 128 个完整步。每步省去 112 KiB 逻辑输入，物理链路字节数未采集。代价为每 rank 增加 3,108 MiB 权重，平均 TPOT 从 51.482 升至 69.311 ms。[权重配置、质量对照与逐层记录](experiments/experiment5-local-mlp-recomputation/README.md)

### 未实现

DAP 双微批和分块归约图均已完成对照测试，两项在当前配置下均未实现预期的通信开销下降。

| 实验与对照 | 集合通信次数 | HCCL 累计时间 | trace 载荷 |
|---|---:|---:|---:|
| 3 · 标准 batch → DAP 双微批预填充 | 58 → 116 | 1.763 → 5.906 ms | 均为 5,974,016 B |
| 4 · 分块归约图 mode=0 → mode=1 | 985 → 985 | 922.215 → 1,130.221 ms | 均为 662,229,504 B |

实验 3 取 rank 0 的 5 次配对中位时间，双微批使相同载荷分两批通信。实验 4 取 rank 0 单次推理，分块后次数和载荷均持平，累计通信时间增加 22.56%。[实验 3 逐轮记录](experiment3-dap-dual-microbatch/results/recorded_trace_summary.txt) · [实验 4 分类型记录](experiment4-chunked-collective/results/recorded_trace_summary.txt)

[补充测试与观察](appendix/README.md)
