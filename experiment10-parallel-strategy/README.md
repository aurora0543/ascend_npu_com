# 实验 10：TP / PP / EP 并行策略组合

## 目标

在本机双卡 Ascend 310P3 上比较 Qwen2.5-7B 的单卡、张量并行与流水线并行。只有模型含专家层时才测试 EP。

## 本机限制与准备

- 本机只有两张卡。TP=2、PP=2 的组合需要四个 rank，无法在此设备上运行。
- 当前 Qwen2.5 checkpoint 是稠密模型（`Qwen2ForCausalLM`），没有专家配置，因此 EP 不适用。
- 当前 `models/Qwen2.5-7B-Instruct` 已是 FP16，339 个张量通过 safetensors 检查，配置字段为 `torch_dtype: float16`。原 BF16 checkpoint 已按用户要求删除。历史转换脚本 `prepare_fp16.py` 仅供 BF16 源权重存在时使用，不能在当前目录上复跑。
- ATB-Models 通用 runner 提供 `--tp` 和 `--pp` 参数。TP=2 可运行。PP=2 首次遇到示例推理器把 micro-batch 列表当成单个对象写属性的问题；`pp_overlay/` 有本地临时修正。修正后，Qwen ATB 图仍在初始化时报告 `SplitOperation` 的 split sizes 总和与切分维度不相等，继而导致 QKV split / attention 初始化失败。调试输出见 [`results/pp2_debug_overlay.log`](results/pp2_debug_overlay.log)，没有可用的 PP 延迟结果。安装目录里的 MindIE/ATB 文件没有被修改。

## 单策略实测结果

使用安装的 ATB-Models runner，固定提示词 `Explain tensor parallelism briefly.`、批大小 1、输入长度上限 128、输出 24 token、相同 FP16 派生模型。每种布局先预热一次，再连续生成五次。下列 E2E 是 runner 返回的生成调用耗时，不包括模型加载与预热。

| 布局 | 使用设备 | 五次 E2E（秒） | 中位数（秒） | 结果 |
|---|---:|---|---:|---|
| TP=1，PP=1 | 1 | 2.1131、2.0814、2.0892、2.0845、2.0846 | 2.0846 | 五次都生成相同的 24-token 文本 |
| TP=2，PP=1 | 2 | 1.4938、1.1582、1.1552、1.1571、1.1544 | 1.1571 | 五次都生成相同的 24-token 文本 |
| TP=1，PP=2 | 2 | — | — | ATB 图初始化失败，未完成预热 |
| TP=2，PP=2 | 需 4 卡 | — | — | 本机无法运行 |

去掉 TP=2 的首个计时样本后，中位数为 1.1561 秒；相较单卡 TP=1 中位数约低 44.5%。这说明 TP=2 对本次短生成负载的端到端延迟有改善，但不能据此推断 TP+PP 组合会更快。样本数为五，且尚未用 profiler 分离计算时间与通信时间。

原始输出：[`results/tp1_repeat.log`](results/tp1_repeat.log)、[`results/tp2_repeat.log`](results/tp2_repeat.log)。BF16 拒绝记录在 [`results/tp2_bf16_rejected.log`](results/tp2_bf16_rejected.log)。PP 图错误详见上面的调试日志。

## 复测方式

在仓库根目录执行：

```bash
source /usr/local/Ascend/cann-9.0.1/set_env.sh
source /usr/local/Ascend/atb-models/set_env.sh
export BIND_CPU=0 RESERVED_MEMORY_GB=3 HCCL_BUFFSIZE=120 BENCH_REPEAT=5
```

单卡基线：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export MASTER_PORT=29651
torchrun --standalone --nnodes=1 --nproc-per-node=1 --master-port=29651 \
  experiment10-parallel-strategy/run_repeated.py \
  --model_path "$PWD/models/Qwen2.5-7B-Instruct" \
  --tp 1 --pp 1 --max_batch_size 1 --max_input_length 128 --max_output_length 24 \
  --input_texts 'Explain tensor parallelism briefly.'
```

双卡 TP：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export MASTER_PORT=29662
torchrun --standalone --nnodes=1 --nproc-per-node=2 --master-port=29662 \
  experiment10-parallel-strategy/run_repeated.py \
  --model_path "$PWD/models/Qwen2.5-7B-Instruct" \
  --tp 2 --pp 1 --max_batch_size 1 --max_input_length 128 --max_output_length 24 \
  --input_texts 'Explain tensor parallelism briefly.'
```

PP 探测需额外设置 `USE_PP_OVERLAY=1`、`MASTER_IP=127.0.0.1` 和空闲的 `MASTER_PORT`，使用两 rank 启动 `run_repeated.py --tp 1 --pp 2`。本机当前会在 QKV split 图初始化阶段失败。

## 当前结论

在这台机器与该模型上，TP=2 已实测快于单卡推理；PP 目前无法运行，混合 TP+PP 也受限于设备数量，因此尚不能回答组合策略是否优于单独 TP 或 PP。要回答该问题，需要可运行 PP 的模型/软件路径和至少四张卡，然后在相同负载下比较 TP=4、PP=4、TP=2×PP=2，并采集通信 profiler 数据。
