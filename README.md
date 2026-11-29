# Ascend MindIE 通信优化实验

在双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0 上测试 Qwen2.5-7B-Instruct FP16，模型通信实验固定采用 TP=2。

6 项模型通信对照中，2 项测到开销下降。请求批处理使集合通信调用次数减少 **50%**，通信数据量持平。开启前缀缓存后，rank 1 在服务启动、预热和请求期间的四类集合通信事件累计耗时下降 **20.4%**。

[已验证实验](已验证实验.md) · [暂时无法进行的实验](暂时无法进行的.md)

## 复跑入口

模型默认路径为 `models/Qwen2.5-7B-Instruct`。

| 实验 | 入口 |
|---|---|
| 前缀缓存 | [MindIE 缓存开关对照](experiment1-prefix-cache/run_prefix_cache_ab.sh) |
| 请求批处理 | [Qwen 逐条与批量执行对照](experiment2-collective-fusion/run_qwen_batch_ab.sh) |
| 小消息通信基线 | [HCCL AllReduce 消息大小扫描](experiment5-small-message-collectives/run_hccl_test.sh) |
| 双卡 TP 环境基线 | 使用 [Ascend 环境脚本](tools/with_ascend_env.sh) 启动 torchrun，通过 [Qwen runner](experiment10-parallel-strategy/run_repeated.py) 运行 TP=2 基线。 |
