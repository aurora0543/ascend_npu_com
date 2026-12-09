# 本阶段交接

## 交付物

- 正式报告：[大模型端侧推理显存与通信协同优化测试报告.md](大模型端侧推理显存与通信协同优化测试报告.md)
- 机器可读汇总：[RESULTS.md](RESULTS.md)、`history/20261208-w8a8-ab-retry1/summary_long.json`、`summary_long.csv`
- 图表：[W8A8协同策略对比](results/w8a8_collaboration_ab.png)
- 完整逐请求数据及服务配置：`history/20261208-w8a8-ab-retry1/<配置>/r<1..3>/`

## 核心结果

固定双逻辑NPU、每卡约24 GiB启动前可用、W8A8 14B、16并发、256输入/64输出token。4配置各3个独立服务实例；每实例有3个500请求轮次。总计12实例、36轮、18,000次请求，全部成功。组合W8A8+Prefix Cache+batch16相对基础batch8输出吞吐+80.7%，TTFT p95 -36.9%，TPOT p95 -45.2%，整卡采样峰值每卡最多增加26 MB。实际HCCL通信字节和缓存命中率没有计数，因此推荐是基于服务性能及显存观测，不声称链路通信量下降。

Transformers卸载/显存感知切分沿用前期已验证的短任务配对结果；当前代码没有可直接使用的异步预取/双缓冲或PP执行，因此未实现该类处理组。MindIE特有开关没有移植到Transformers。

## 复现

从仓库根目录运行 `bash experiments/memory-communication-optimization/run_matrix.sh`。需本机NPU、MindIE 3.1.0及忽略于Git的本地W8A8模型权重。复测脚本默认创建带UTC时间戳的新目录，并在发现已有运行日志时拒绝覆盖。汇总器和绘图器可通过第一个参数指定结果目录。运行辅助：`generate_workload.py`、`summarize_matrix.py`、`plot_matrix.py`。

本轮服务矩阵在2026-12-09 02:35结束，确认进程全部退出，npu-smi显示两卡回到空闲；没有本阶段后台任务遗留。
