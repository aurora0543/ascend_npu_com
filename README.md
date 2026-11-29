# Ascend MindIE 通信优化实验

本项目在 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0 上研究 Qwen 推理的通信开销与可控精度。工作区不包含模型权重、原始 profiler trace 或服务密钥；仓库只保留可复核的关键日志摘录和汇总。

## 环境

- 2 × Ascend 310P3（device 0、1）
- CANN 9.0.1、MindIE 3.1.0、安装目录中的 ATB-Models
- Python 3.11、torch/torch_npu 与 MPICH
- 本地 FP16 模型路径可通过 `MODEL_DIR` 指定；默认路径为 `models/Qwen2.5-7B-Instruct`

常用环境加载：

```bash
source /usr/local/Ascend/cann-9.0.1/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/atb-models/set_env.sh
```

实验1 MindIE A/B：

```bash
./experiment1-prefix-cache/run_prefix_cache_ab.sh
```

双卡 HCCL 代理实验（当前保留的实验 2 融合/压缩验证）：

```bash
tools/run_proxy_experiments.py --only 2,2-int8 --dry-run
tools/run_proxy_experiments.py --only 2,2-int8
```

## 实验导航

- [原始通信优化方法清单](MindIE已实现通信优化方法.md)
- [实验总览](EXPERIMENTS.md)
- [实验去留状态](EXPERIMENT_DECISIONS.md)
- [实验记录和环境](EXPERIMENT_NOTES.md)
- [红色实验停止说明](RED_EXPERIMENTS.md)
- 保留的 `experimentN-*` 目录含当前可用或仍可推进的方法和复现命令。

## 模型与结果

模型目录、测试输出、profile 数据、服务日志、缓存和编译生成物由 `.gitignore` 排除。共享模型位于 `/workspace/shared_assets/models`，该目录只读。若本地已准备权重，可将其放到 `models/` 或在运行命令中指定权重路径。

## 当前验证摘要

- 实验1 Prefix Cache 已在 Qwen TP=2 上验证：TTFT 中位数下降约 29.8%，命中 9/10 个测量请求。
- 实验2 原生合批在 Qwen TP=2 上使两请求的 AllReduce 调用数减半、payload 不变；关闭 profiler 的交错短测中，两请求完成时延下降 49.7%。INT8/打包代理仍未接入模型。
- 实验3 的 Qwen DAP paired-prefill 实测增加 collective 启动且变慢，已停止该路线；其他停止项见红色实验说明。
- Qwen3-30B-A3B 是共享目录中的合适 MoE 通信候选，ATB 可识别其 Qwen3-MoE 配置；当前容器 RAM 限额 32 GiB，EP=2 权重加载触发 OOM。本次生成的 FP16 副本已删除，共享源权重未修改。
