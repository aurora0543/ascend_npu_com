# 实验 5 · 局部 MLP 重计算

本实验以额外 MLP 权重换取更少的 decode AllReduce。每复制一层，每 rank 理论新增 194.25 MiB FP16 权重，并省去每 decode token 一次 7 KiB 逻辑输入的 MLP AllReduce。理论计数不代表实测通信时间。

## 采集与分析

当前入口是 PyTorch/HCCL 重建实现，使用 Transformers 4.46.3 的 Qwen2 eager attention；这次重测不沿用旧 MindIE 归档时间。主机须能同时加载两个进程的 checkpoint，两个 NPU 须有足够权重和 KV cache 空间。

请先按根 README 准备环境和 Python 依赖。[运行环境](../../README.md#运行环境)

```bash
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
cd experiments/experiment5-local-mlp-recomputation
export MODEL_DIR="${MODEL_DIR:-$PWD/../../models/Qwen2.5-7B-Instruct}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
bash run_ab.sh --tokens 160
```

启用 profiler 的单次运行结束后，本轮 `analysis/experiment5-comparison.csv` 提供优化前后对照；`analysis/metrics.csv` 保存通信、推理时延、显存代价和 FP16 精度诊断。同目录还有逐配置 CSV、逐样本 CSV 和 PNG。原始采集与分析完成后写入 `COMPLETE`；输出完全一致时额外写入 `ACCEPTED`。输出序列发生分歧时，写入 `PRECISION_DIVERGENCE` 并继续保留完整测量表，不把分歧标成等价输出。

采集按一轮平衡变换顺序运行 Baseline、V1、R4、R8、R16，每个配置每轮一次。每轮内验证同配置两个 rank 的输出一致，并分别检查相对 Baseline 的序列。每步保存 top-8 logits；在生成序列分歧之前的相同上下文中计算候选交集上的最大/平均绝对 logit 差、top-1/top-2 间隔、候选交集大小和 token 一致率。分歧写入 `PRECISION_DIVERGENCE`，仍保存完整通信和代价表。AllReduce 计数和逻辑输入字节必须通过核验。每次运行写入独立的 JSON、逐 rank 的 torch_npu profiler 原始数据与自动导出的 trace。模型加载完成后才启动采集，不再用外层 msprof 包裹 torchrun。

`plot.py` 同时打印全部 decode 步的结构计数和 profiler 采样窗口的 HCCL 次数、累计事件时长、逻辑载荷。默认采样前 16 个 decode 步，排除 prefill 和模型加载；完整生成仍为 160 token。`--profile-steps` 可调整采样长度，实际窗口长度保存到 rank JSON 并显示在终端和图上。HCCL event 时长可能重叠，逻辑载荷不是物理链路流量。新运行写入 `results/experiment5-local-mlp-recomputation-<UTC时间码>/`，汇总表写入本轮的 `analysis/`。

## 实测验收

160 个输出 token 对应 159 个 decode 步。Baseline 应为每 rank 每步 56 次 AllReduce、401,408 B；R16 应为 40 次、286,720 B。若显存不足，先确认没有其他服务占卡；R16 还需要容纳额外复制权重。更多公共说明见[根 README](../../README.md)。

## 编译与超时

入口显式设置 `torch.npu.set_compile_mode(jit_compile=False)`，避免递增 KV 长度导致逐形状静态编译。运行日志记录模型加载完成和 token 进度、每步耗时。采样导出会在第 16 个 decode 步后同步发生；`inference_seconds` 只累计前向步骤耗时，排除离线解析等待。`VARIANT_TIMEOUT` 默认为 300 秒，覆盖单配置加载、160-token 推理、采样窗口解析；超时写 `FAILED` 并停止后续配置。所有配置采集完成、进程正常退出、同配置两个 rank 一致且 profiler 事件数核验通过后写 `COMPLETE`；相对 Baseline 的输出不一致保留 `QUALITY_FAILED` 且不写 `ACCEPTED`。完全一致时才额外写入 `ACCEPTED`。

## 最终验收结果

五配置、双 rank 的 160-token 输出全部与本轮 Baseline 一致，所有采样事件计数核验通过，各进程正常退出；采集脚本退出码为 0，写入 `COMPLETE` 和 `ACCEPTED`。R16 调用数/逻辑输入减少 28.57%，但本轮累计通信事件时长没有下降。[最终验收明细和数据](history/20261130T115912Z/run_summary.md)。旧失败采集只作追溯，不代表当前验收状态。

## FP16 数值一致性

复制层在本卡分别计算两份与 TP=2 相同尺寸、连续布局的 MLP 分片，再把两份 FP16 部分结果本地相加；不把它们合成一次完整矩阵乘法。这样尽量保留 Baseline 的舍入边界，又省去跨卡 AllReduce。代价是同卡需要执行两份分片计算，性能必须重新测量。

每次生成保存各步前两名 token 的 logits，以定位接近或并列候选导致的贪心输出分岔。解码对所有配置统一使用稳定 FP16 argmax：最大分数一个 FP16 ULP 范围内的候选视为数值并列，并选择 token ID 较小者。此前第 108 个 token 的诊断中，Baseline 前两名分数相等，而局部重计算仅高一个 FP16 ULP，导致贪心路径分叉。稳定并列规则不放宽最终 token 序列校验；各复制层配置仍须与同一轮 Baseline 完全一致。旧采集结果不会被本次修订覆盖。
