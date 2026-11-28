# 实验 1：前缀 KV 缓存复用

## 目标与开关

让相同长前缀的请求复用已计算的 KV cache，跳过重复 prefill 计算及该部分 TP 通信。它不会消除剩余 prefill 或 decode 的 collective。

MindIE 3.1.0 中此功能默认关闭，可在模型 `ModelConfig` 中设置：

```json
"plugin_params": "{\"plugin_type\":\"prefix_cache\"}"
```

本机安装包验证过：字段缺省时 `enable_prefill_pa=False`；配置 `prefix_cache` 后为 `True`。双卡 TP 下各 rank 复用本地 KV；缓存命中会跳过前缀 token 的 prefill，但 MindIE 会至少保留一个 token 继续计算。Qwen TP 图中的 AllReduce 仍用于剩余计算，所以应分别观察命中率和 collective 时间。

## 当前有效实验：`results/20261128T110929Z`

固定负载为共享 256 词前缀、每次不同后缀，10 个测量请求，每次生成 16 token。MindIE 服务启动探测和独立预热也被 profiler 记录，因此 profiler 汇总覆盖整段服务运行（启动/预热、就绪探测和测量请求），并非只包含 10 个测量请求。

| 指标 | Baseline 中位数 | Prefix cache 中位数 | 变化 |
|---|---:|---:|---:|
| TTFT | 138.838 ms | 97.472 ms | -29.8% |
| TPOT 流间隔代理值 | 53.028 ms | 53.265 ms | +0.4% |
| 请求总耗时 | 932.386 ms | 895.118 ms | -4.0% |

MindIE `Prefix Cache Reporter` 显示，10 个测量请求里首个请求未命中；其后 9 个请求各复用了 256 个 token。命中请求有 299 个输入 token，其中 256 个缓存命中，单请求命中率约 85.6%。

msprof 导出的 rank/device 1 HCCL 报告：

| Collective | Baseline 次数 | Prefix cache 次数 | Baseline 累计时间 | Prefix cache 累计时间 |
|---|---:|---:|---:|---:|
| AllReduce | 8,169 | 8,320 | 2,780.039 ms | 1,973.172 ms |
| AllGather | 298 | 303 | 92.380 ms | 224.829 ms |
| AllGatherv | 228 | 228 | 209.815 ms | 213.081 ms |
| ReduceScatterV | 224 | 224 | 190.253 ms | 193.569 ms |

本轮 AllReduce 次数没有下降（高约 1.8%），但报告中的累计设备时间低约 29.0%，平均每个 AllReduce 从 0.340 ms 降至 0.237 ms。四类 collective 的累计事件时间之和从 3,272.487 ms 降至 2,604.650 ms（-20.4%）；这不是端到端通信关键路径时间，且 AllGather 累计时间本轮反而增加。结果支持前缀命中减少了主要 AllReduce 的时间开销，但不表示每类通信都变少，也不能将异步 collective 的累计时长直接当作请求延迟节省量。

报告和原始数据：[`communication_summary.csv`](results/20261128T110929Z/communication_summary.csv)、[`analysis.md`](results/20261128T110929Z/analysis.md)、两组 CSV、MindIE 日志与 `baseline_msprof/`、`prefix_cache_msprof/`。msprof 的 HCCL 统计由 CANN 9.0.1 的 `--export=on --type=db` 导出后从 `hccl_single_device.db` 汇总；本轮可用的匹配报告来自 rank/device 1。

## 自动复测

从仓库根目录，在安装 MindIE/CANN 的容器交互 shell 中执行：

```bash
./experiment1-prefix-cache/run_prefix_cache_ab.sh
```

脚本验证 checkpoint 的 Safetensors 权重为 FP16，写入 `torch_dtype=float16`，生成权限 640 的 baseline/prefix-cache 配置，加载运行环境，依次启停两组服务并运行请求。默认启用 `msprof --hccl=on --task-time=on --runtime-api=on`。设置 `PROFILE=0` 可关闭 profiler；带 profiler 的请求延迟不要和未采集 profiler 的旧数据直接比较。

默认设备 0,1、端口 1025、256 个共享前缀词和 16 个输出 token。端口占用时可改为：

```bash
PORT=1125 ./experiment1-prefix-cache/run_prefix_cache_ab.sh
```

可用 `N_REQUESTS`、`PREFIX_WORDS`、`MAX_TOKENS`、`MODEL_DIR` 调整负载与模型路径。每次运行写入 `results/<UTC run-id>/`。HCCL 时间来自 msprof 的 profile 全程，包含服务启动预热、就绪探测、请求预热和测量请求；对精确测量请求区间做单独 profiler 标注仍是后续改进项。
