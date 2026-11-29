# 实验 4：分块归约图

结果对比 Qwen TP=2 的 mode=0 与 mode=1。两种 mode 每次推理均为 985 个 HCCL 集合通信调用，trace API 载荷均为 662,229,504 B；HCCL 事件累计时间为 922.215 与 1,130.221 ms。mode=1 构建 split/reduce/reduce/concat 图，但没有减少调用或载荷。

逐类型计数和事件时间见 `results/recorded_trace_summary.txt`；请求输出校验见 `results/recorded_generation_summary.txt`。
