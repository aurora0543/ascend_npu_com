# 运行时显存优化：实验结果与可观测性

运行时缓存实验独立于权重容量实验。权重方法的容量、精度和性能汇总见 [METHOD_RESULTS.md](METHOD_RESULTS.md)。本页只报告MindIE 3.1.0 / ATB的Paged KV Cache核查及Prefix Cache显存A/B。

## Paged KV Cache / PagedAttention

MindIE 3.1.0 / ATB serving的KV cache使用分页块路径。当前服务配置没有PagedAttention启停项；`ScheduleConfig.cacheBlockSize`设置每个KV block的token数（本轮为128），不代表分页机制开关。因而没有把不同block size或不同后端包装为“PagedAttention开/关”对照，也没有改造底层实现。

运行日志会给出初始化的NPU/CPU KV block总数（历史MindIE日志示例可见 `Initialized KV cache overview` / `NpuBlockNum`），Prefix Cache插件在部分旧实验日志中也会报告已匹配token和命中率。但本次14B运行留下的MindIE/ATB日志没有已用block数、可用block数、碎片字节或前缀命中率计数；日志采集到的KV pool预算和`npu-smi`整卡占用不能替代这些实际利用率指标。因此当前可确认原生分页实现及block size配置，不能量化本机14B上的碎片减少或缓存利用率改善。

## Prefix Cache：14B同负载A/B

使用本机14B FP16、MindIE 3.1.0 / ATB、固定NPU 0/1 TP=2，两组均为8并发、16请求、每请求256输入token和32输出token；服务参数固定为KV预算4 GiB、`cacheBlockSize=128`、`maxBatchSize=8`、`maxPrefillTokens=1024`和`maxSeqLen=512`。工作负载由相同脚本生成：请求共用前缀并保留不同请求尾部。基线关闭插件，处理组设置`plugin_type=prefix_cache`。每组为单轮短测，以下延迟和吞吐仅作为方向性结果。

| 指标 | Prefix关闭 | Prefix开启 | 变化 |
|---|---:|---:|---:|
| 成功请求 | 16/16 | 16/16 | — |
| TTFT p95 | 1078.7 ms | 691.3 ms | -35.9% |
| TPOT p95 | 126.1 ms | 118.5 ms | -6.0% |
| 输出吞吐 | 61.2 token/s | 67.0 token/s | +9.5% |
| NPU0整卡采样峰值 | 21,257 MB | 21,523 MB | +266 MB |
| NPU1整卡采样峰值 | 21,051 MB | 21,317 MB | +266 MB |

Prefix Cache开启组的TTFT和吞吐在本轮有所改善，但整卡峰值没有下降。服务按4 GiB配置了KV预算；这不是本轮实际活跃KV tensor容量的测量值。`npu-smi`统计的是整卡使用量，采样也不能分辨权重、固定KV池、工作区及其他分配。因此不据此声称缓存复用减少了实际HBM占用。缓存块利用率、块命中和前缀token命中计数未在保留日志中出现，运行时KV节省仍未证实。

原始记录、两份服务配置、采样日志及逐请求结果位于 [history/runtime-cache-20261208](history/runtime-cache-20261208/)；机器可读汇总为 [runtime_prefix_cache_ab.json](history/runtime-cache-20261208/runtime_prefix_cache_ab.json)。

## 证据边界与后续可用性

- 现有MindIE 14B Prefix Cache证据包含50请求性能结果和NPU采样，但旧采样未在服务实际运行期间记录出有用变化；本页新增固定同工作负载A/B，提供逐卡整卡峰值和延迟指标。
- Prefix Cache性能差异仅一轮，不能推广为稳定收益。实际缓存容量、使用/空闲block数、碎片和命中率仍是缺项；若后续MindIE版本提供可访问的block/插件计数器，可直接复用本页负载和服务配置补采。
- PagedAttention没有受支持的禁用对照。`cacheBlockSize`对比只能回答块大小变化的影响，不能单独证明分页机制本身的收益。
- 当前证据属于MindIE/ATB；未将其他框架或后端结果合并进来。
