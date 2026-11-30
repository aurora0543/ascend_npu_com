# 实验 5 · 局部 MLP 重计算

本实验以额外 MLP 权重换取更少的 decode AllReduce。每复制一层，每 rank 理论新增 194.25 MiB FP16 权重，并省去每 decode token 一次 7 KiB 逻辑输入的 MLP AllReduce。理论计数不代表实测通信时间。

## 采集与分析

当前入口是 PyTorch/HCCL 重建实现，使用 Transformers 4.46.3 的 Qwen2 eager attention；这次重测不沿用旧 MindIE 归档时间。主机须能同时加载两个进程的 checkpoint，两个 NPU 须有足够权重和 KV cache 空间。

```bash
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
cd experiments/experiment5-local-mlp-recomputation
export MODEL_DIR="$PWD/../../models/Qwen2.5-7B-Instruct"
export ASCEND_RT_VISIBLE_DEVICES=0,1
bash run_ab.sh --tokens 160
cd ../..
python3 tools/plot.py experiment5
```

采集按一轮平衡变换顺序运行 Baseline、V1、R4、R8、R16，每个配置每轮一次。每轮内验证同配置两个 rank 的输出一致，并分别记录相对 Baseline 的序列质量检查；后者失败写入 `QUALITY_FAILED`，终端和图明确标注。AllReduce 计数和逻辑输入字节必须通过核验。每次运行写入独立的 JSON、逐 rank 的 torch_npu profiler 原始数据与自动导出的 trace。模型加载完成后才启动采集，不再用外层 msprof 包裹 torchrun。

`plot.py` 同时打印全部 decode 步的结构计数和 profiler 采样窗口的 HCCL 次数、累计事件时长、逻辑载荷。默认采样前 16 个 decode 步，排除 prefill 和模型加载；完整生成仍为 160 token。`--profile-steps` 可调整采样长度，实际窗口长度保存到 rank JSON 并显示在终端和图上。HCCL event 时长可能重叠，逻辑载荷不是物理链路流量。新运行写入 `results/experiment5-local-mlp-recomputation-<UTC时间码>/`，汇总表写入 `resource/latest/experiment5-local-mlp-recomputation.csv`。

## 实测验收

160 个输出 token 对应 159 个 decode 步。Baseline 应为每 rank 每步 56 次 AllReduce、401,408 B；R16 应为 40 次、286,720 B。若显存不足，先确认没有其他服务占卡；R16 还需要容纳额外复制权重。更多公共说明见[根 README](../../README.md)。

## 编译与超时

入口显式设置 `torch.npu.set_compile_mode(jit_compile=False)`，避免递增 KV 长度导致逐形状静态编译。运行日志记录模型加载完成和 token 进度、每步耗时。采样导出会在第 16 个 decode 步后同步发生；`inference_seconds` 只累计前向步骤耗时，排除离线解析等待。`VARIANT_TIMEOUT` 默认为 300 秒，覆盖单配置加载、160-token 推理、采样窗口解析；超时写 `FAILED` 并停止后续配置。只有所有配置完成、同配置两个 rank 一致且 profiler 事件数核验通过才写 `COMPLETE`；相对 Baseline 的输出等价状态单独记录，不因通信计数正确就视为质量通过。

## 修复后的实测结果

一轮五配置的全部 160-token 推理已完成，Baseline 前向步骤累计约 26.8 秒，R16 约 37.4 秒。全部 profiler 采样计数通过核验，但 V1/R16 从第 108 个输出 token 起与 Baseline 不同，不能作为等价输出优化通过验收。[逐 rank 指标、质量结果和测量窗口](history/20261130T105608Z/run_summary.md)。
