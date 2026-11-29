# 实验 3：DAP 双微批预填充

现存结果记录标准 batch 与 DAP 双微批的 TP=2 对照。当前交付保留逐轮 HCCL 调用数、通信事件时间和 trace 载荷；原临时测试包装器未包含在保存资源中。

结果：标准 batch 为 56 次 AllReduce + 2 次 AllGather，累计事件时间中位数 1.763 ms，trace 载荷 5,974,016 B；DAP 为 112 + 4 次，时间 5.906 ms，载荷相同。原记录见 `results/recorded_trace_summary.txt`。
