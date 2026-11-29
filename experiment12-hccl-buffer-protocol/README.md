# 实验 12：HCCL 缓冲区与协议调优

## 目标

根据真实消息大小分布测试 HCCL 可支持的缓冲配置，判断是否能降低集合通信开销。

## 初步实现方案

原始方法表提到 ATB `hccl_buffer`，但具体配置键必须针对本机 MindIE 3.1.0 / ATB 版本核实。本轮先用 CANN HCCL Test 验证环境变量 `HCCL_BUFFSIZE`；一次只更改一个受支持参数，不猜测未文档化的环境变量。

## 首轮实测

在双卡 fp32 AllReduce 上比较 `HCCL_BUFFSIZE=120` 与 `256`，消息大小 1–64 MiB，20 次迭代、5 次预热，均通过正确性检查。各尺寸平均时延如下（120 MB / 256 MB）：

| 消息大小 | 120 MB (微秒) | 256 MB (微秒) |
|---:|---:|---:|
| 1 MiB | 121.32 | 118.95 |
| 2 MiB | 179.31 | 187.18 |
| 4 MiB | 340.56 | 339.96 |
| 8 MiB | 672.11 | 669.50 |
| 16 MiB | 1334.60 | 1330.57 |
| 32 MiB | 2667.86 | 2664.68 |
| 64 MiB | 5334.52 | 5324.68 |

原始输出见实验 5 目录中的 [`hccl_buffsize_120.txt`](../experiment5-small-message-collectives/hccl_buffsize_120.txt) 与 [`hccl_buffsize_256.txt`](../experiment5-small-message-collectives/hccl_buffsize_256.txt)。

## 当前结论

单轮结果没有显示稳定的缓冲区收益：4–64 MiB 差异不超过约 0.4%，1–2 MiB 则有数个百分点波动。需要按交替顺序至少重复 5 轮，比较中位数与离散程度。HCCL Test 的微基准不能替代 MindIE Qwen TP 的 profiler 验证。

ATB-Models 的配置文件还提供独立的 `llm.parallel_options.hccl_buffer`，通过 runner 的 `llm_config_path` 可传入。Qwen TP=2 五次 A/B（64/128/256）已运行，结果与配置快照见[`results/qwen_hccl_buffer_ab_20261128.md`](results/qwen_hccl_buffer_ab_20261128.md)。不同值没有导致模型失败，但 64/128/256 的中位数差异小且样本顺序有漂移，当前不认定通信收益；建议后续仅对 64 与 128 做交错 profile 重复并比较 HCCL wait/total time。

## 目标 domain 透传核查（2026-11-29）

分别独立启动 64 和 128 配置后，两个 rank 均显示 attention 使用 domain=2，`ExternalCommManager::GetHcclSubCommDomain()` 日志均为 `route=self-assigned global_comm=absent`。该函数只在 global communicator 存在时进入 `HcclCreateSubCommConfig` 并设置 `hcclBufferSize`；当前目标路径不经过此 API。因此 64/128 到达 `CommInfo`，但尚未应用于 attention communicator，本轮没有做参数生效后的交错性能测试。两组 rank 日志摘录见 [`evidence/20261129/experiment12-domain.txt`](../evidence/20261129/experiment12-domain.txt)。
