# 实验 3：通信任务优先级调度

## 目标

让时延敏感的集合通信更早提交，减少可避免的流与事件依赖，使通信与独立计算有更多重叠机会。

## 初步实现方案

先采集一个 transformer block 的 ATB 时间线，标出通信提交、事件等待、计算区间及其依赖。若延迟来自模型侧串行依赖，再改 ATB 图或流调度。不要假设环境变量能重排 HCCL 内部队列，也不要对私有 HCCL 二进制做热补丁。

## 首轮实验

构造含独立计算和通信的双 rank 微基准，测量通信等待间隙、重叠比例、端到端操作时间，并校验输出。随后使用固定请求负载比较模型时间线。

## 本机可行性与当前状态

Qwen TP=2 请求级 profile 已取得。实验2汇总的 LCOC 开/关 A/B 显示两组都是 224 AllReduce + 8 AllGather、HCCS payload 都是 4.658 MB；单次 profiled E2E 几乎相同（8.425/8.424 s），rank 之间的 Wait Time 变化方向不一致。ATB-Models 没有 Qwen TP per-collective 优先级/stream hook；现有 LCOC toggle 没有证明通信等待稳定下降。本实验以“当前路径无收益”结项，不盲目改序。详情见[Qwen A/B结果](../experiment2-collective-fusion/results/qwen_tp2_ab_20261128.md)。

## 判定标准

以 profiler 中的等待时间和通信/计算重叠比例为主证据，并要求数值正确。

2026-11-29 重跑 `run_ready_order.py` 的 FIFO/critical-first 交错对照，仍是独立双卡 HCCL 程序。critical-first 降低该程序 critical 张量的 host-read 时间，但它未接入 Qwen scheduler，也没有模型微批就绪事件；不能表述为 Qwen 通信优先级调度已实现。日志见 [`evidence/20261129/experiment3-independent.txt`](../evidence/20261129/experiment3-independent.txt)。
