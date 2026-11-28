# 实验 6：异步传输与双缓冲

## 目标

让第 n+1 块传输与第 n 块计算重叠，隐藏依赖允许隐藏的通信等待时间。

## 初步实现方案

需要修改 ATB/模型调度，并明确控制 stream、event 与缓冲区所有权。先从模型图中找到后续传输数据已就绪、且不依赖前一块计算结果的操作，再用双缓冲原型验证。

## 首轮实验

对同一批数据分别执行串行和重叠版本，记录总传输时间、暴露等待、重叠比例及缓冲区占用。验证任一缓冲区都不会在异步操作完成前被覆盖，并校验最终输出。

## 本机可行性与当前状态

Qwen TP=2 的 ATB `mempool_type=ASYNC_WRITE` 请求 profile 输出与 baseline 一致，HCCL 仍是 224 AllReduce + 8 AllGather，HCCS payload 为 4.665 MB（baseline 4.658 MB）。该异步路径写 KV cache，不降低 TP collective；实验8合成 async pipeline 也比串行慢约4.5%。本项对通信目标无收益，停止 Qwen 图改动。详情见[Qwen A/B结果](../experiment2-collective-fusion/results/qwen_tp2_ab_20261128.md)。

## 判定标准

要求时间线显示暴露通信等待下降且输出正确；仅有异步 API 调用不能作为有效证据。
