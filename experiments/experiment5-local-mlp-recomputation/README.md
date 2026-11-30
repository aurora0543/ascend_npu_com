# 实验 5 · 局部 MLP 重计算

本实验以额外 MLP 权重换取更少的 decode AllReduce。每复制一层，每 rank 理论新增 194.25 MiB FP16 权重，并省去每 decode token 一次 7 KiB 逻辑输入的 MLP AllReduce。理论计数不代表实测通信时间。

## 采集与分析

当前入口是 PyTorch/HCCL 重建实现，使用 Transformers 4.46.3 的 Qwen2 eager attention；这次重测不沿用旧 MindIE 归档时间。主机须能同时加载两个进程的 checkpoint，两个 NPU 须有足够权重和 KV cache 空间。

```bash
python3 -m pip install 'transformers==4.46.3' accelerate safetensors
cd experiments/experiment5-local-mlp-recomputation
export MODEL_DIR="$PWD/../../models/Qwen2.5-7B-Instruct"
export ASCEND_RT_VISIBLE_DEVICES=0,1
RECOMPUTATION_ROUNDS=5 bash run_ab.sh --tokens 160
cd ../..
python3 tools/plot.py experiment5
```

采集按 5 轮平衡变换顺序运行 Baseline、V1、R4、R8、R16，每个配置每轮一次。每轮内验证两个 rank 的输出 token 序列一致，并校验 AllReduce 计数和逻辑输入字节。每次运行写入独立的 JSON、`msprof` 原始数据与导出数据库。

`plot.py` 同时打印 decode-token 结构计数和整段进程 profiler 的 HCCL 次数/累计时长、逐轮变化与范围；整段窗口包含 prefill，不能和 decode-token 行直接比较。HCCL event 时长可能重叠，逻辑载荷不是物理链路流量。新运行写入 `results/experiment5-local-mlp-recomputation-<UTC时间码>/`，汇总表写入 `resource/latest/experiment5-local-mlp-recomputation.csv`。

## 实测验收

160 个输出 token 对应 159 个 decode 步。Baseline 应为每 rank 每步 56 次 AllReduce、401,408 B；R16 应为 40 次、286,720 B。若显存不足，先确认没有其他服务占卡；R16 还需要容纳额外复制权重。更多公共说明见[根 README](../../README.md)。
