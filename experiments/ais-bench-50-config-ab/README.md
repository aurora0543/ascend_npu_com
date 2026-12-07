# AIS-Bench 50 并发配置对照

长期实验的逐轮结果与正向组合汇总见仓库根目录 [AIS_BENCH_50_REPORT.md](../../AIS_BENCH_50_REPORT.md)。

启动可断点续跑的完整矩阵（基线、六个单项、15 个两两组合、正向组合复测、追加多项组合）：

```bash
python3 experiments/ais-bench-50-config-ab/longrun.py
# 中断后用同一个结果目录继续，已经完成的轮次不会重跑：
python3 experiments/ais-bench-50-config-ab/longrun.py --run-dir results/ais-bench-50-longrun-<UTC时间>
```

原始运行保存在 `results/ais-bench-50-longrun-<UTC时间>/`；`manifest.json` 保存检查点，`heartbeat.json` 每分钟更新。每轮结束把请求数据、配置、日志及校验信息同步到本目录 `history/<UTC时间>/`，便于随 Git 发布。早期探索归档于 `history/preliminary/`，不与清理后的矩阵混算。

单独执行任意组合也可使用编号，例如 `bash experiments/ais-bench-50-config-ab/run_profile.sh 1+2+6`。每轮有服务互斥锁，避免同一套 NPU 上并行启动本工具。

本目录独立于已有实验，统一用 AIS-Bench 对 MindIE 服务做 50 并发 A/B。导出的验收报告只保留 TTFT 和 TPOT；不运行 msprof，也不导出通信统计。每次运行生成 50 条相同长度的请求、服务 JSON、AIS-Bench 原始日志及 `metrics.txt`。

```bash
MODEL_DIR="$PWD/models/Qwen2.5-7B-Instruct" \
  bash experiments/ais-bench-50-config-ab/run_profile.sh baseline

MODEL_DIR="$PWD/models/Qwen2.5-7B-Instruct" \
  bash experiments/ais-bench-50-config-ab/run_profile.sh experiment1-prefix-cache
```

默认最多生成 128 token；可用 `AIS_BENCH_OUTPUT_TOKENS` 调整。50 条请求共享相同的前置上下文，便于前缀缓存配置命中。结果分开写入 `results/ais-bench-50-<profile>-<UTC时间>/`。报告输出包括 AIS-Bench 的 TTFT、TPOT 行，原始完整统计留存在该轮日志中。

## 仓库现有实验能否只靠 MindIE 配置切换

| 实验 | 仓库里实际的 A/B 开关 | 能否只改 MindIE JSON 后直接用此 AIS-Bench 服务复测 |
|---|---|---|
| 1 前缀缓存 | `ModelConfig.plugin_params` 设置 `plugin_type=prefix_cache` | 可以，已提供基线与变体入口 |
| 2 请求合批 | `run_pa.py` 中单条请求与原生 batch=2 的工作负载对照 | 不是 MindIE JSON 开关；AIS-Bench 50 条独立流式请求不能等价成原生 batch=2 |
| 3 DAP 双微批 | ATB-Models `micro_batch` 配置加自定义 `dap_forward` 包装器 | 不能只改 MindIE JSON；需要匹配的 ATB 配置和 DAP 执行路径 |
| 4 分块通信 | 编译 MindIE-LLM/ATB 补丁库，再用 `QWEN_TP_CHUNK2` 选择图 | 不能只改 JSON；依赖构建后的补丁库 |
| 5 局部 MLP 重计算 | 自定义 PyTorch/HCCL 模型实现及复制层参数 | 不是 MindIE 服务配置项 |
| 6 异步传输/双缓冲 | 仓库只有用户命令 A/B 收集器，没有可切换的异步实现 | 当前没有可运行的变体 |

## 本轮按方法调整的六项对照

用户允许调整方法后，本轮使用下表的实际服务配置/环境变量，保留对应研究方向。实验 3–6 是替代方法，不等同于旧实验实现；无需编译补丁。支持配置字段不代表已经得到收益，逐组由 AIS-Bench 实测验收。

| 运行 profile | 本轮实际变更 | 与旧实验关系 |
|---|---|---|
| `experiment1-prefix-cache` | 开启 `prefix_cache` | 沿用旧实验 1 |
| `experiment2-batching` | `ScheduleConfig.maxBatchSize: 8 → 50` | 将离线合批改成服务调度合批，客户端仍是 50 并发 |
| `experiment3-async-scheduling` | `MINDIE_ASYNC_SCHEDULING_ENABLE=1` | 用现有异步调度流水线替代 DAP 包装器 |
| `experiment4-prefill-budget` | `maxPrefillBatchSize: 8 → 2`，`maxPrefillTokens: 4096 → 2048` | 改成限制预填充调度工作量；没有分块 collective 或单请求 chunked prefill；token 预算须不小于 `maxInputTokenLen=1800` |
| `experiment5-dp2` | 两个模型实例分别绑定单芯片，`worldSize=1` | 用完整模型副本替代部分 MLP 复制，取消实例间 TP 依赖；有额外权重/KV 容量成本 |
| `experiment6-dual-stream` | `ATB_USE_TILING_COPY_STREAM=1` | 使用安装包已有双 stream 功能；不声称实现旧实验的通信双缓冲 |
| `combined` | 前缀缓存 + 服务 batch 上限 50 | 验证组合是否同时改善 TTFT 和 TPOT |

将运行命令末尾 profile 换成上述名字即可执行。基线服务调度 batch 上限保持原配置的 8，客户端最大并发始终为 50，各 profile 使用相同 prompt、采样参数、128-token 输出上限。

完整顺序执行基线、六个单项和组合：

```bash
bash experiments/ais-bench-50-config-ab/run_suite.sh
```

`run_suite.sh` 按顺序启停服务，保存所有成功和失败组的日志，失败组不生成达标数据。汇总表位于本目录 `results.md`、`comparison.csv`，套件目录也保留一份副本。

实验 6 早期双 stream 组和额外尝试的 `experiment6-async-batching`（实验 2+3 组合）都出现过 50/50 请求失败，服务日志记录 backend 被 SIGKILL。排查发现多轮启停遗留的孤儿 IPC 文件占满共享内存，容器 OOM 计数增加；清理后双 stream 重测 50/50 成功，OOM 计数没有增加。早期失败单独保留，不能归因于配置不支持。

每轮启动前和退出后自动清理**所属 PID 已不存在**的 MindIE IPC 文件，包含多实例索引；不删除活跃进程的文件。`memory_before.txt`、`memory_after.txt` 记录共享内存占用和容器 OOM 计数。该资源清理是连续运行本套件的先决条件，不属于优化因素。

`request_metrics.csv` 导出逐请求 TTFT、TPOT。`slo_summary.json` 给出平均值、p50、p95，以及 TTFT ≤ 2000 ms、TPOT ≤ 100 ms、两项同时满足的请求比例。达成率以所有提交请求为分母，失败、空输出、输出不足两个 token 均不计达标。TPOT 从 AIS-Bench 原始记录按 `(seq_latency - prefill_latency) / (generate_tokens_len - 1)` 计算，单位为 ms。
