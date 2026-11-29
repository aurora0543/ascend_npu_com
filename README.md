# Ascend MindIE 通信优化实验

双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、Qwen2.5-7B-Instruct FP16，模型通信实验固定 TP=2。

## 已测到的通信收益

| 方法 | 集合通信次数 | HCCL 通信时间 | 通信数据量 |
|---|---:|---:|---:|
| 前缀缓存关闭→开启 | 8,919→9,075 次 | **3,272.487→2,604.650 ms，下降 20.4%** | 未采集 |
| 两条请求逐条→原生 batch | **1,856→928 次，下降 50%** | rank 0 中位数 688.935→223.121 ms；rank 1 中位数 131.878→78.664 ms | 25,115,648→25,115,648 B |
| 选择性 MLP 本地重计算 Baseline→R16 | **56→40 次/Decode Token/Rank，下降 28.57%** | rank 0：2.099→1.084 ms/token；rank 1：2.402→1.341 ms/token | 逻辑输入省去 114,688 B/Token/Rank；复制权重 3,108 MiB/Rank |

[完整实验结果](已验证实验.md) · [统一指标与组合测试安排](通信开销统一测试规范.md)

5 个主实验中有 3 个测到通信开销下降：原生 batch 调用数减半、前缀缓存的 HCCL 累计时间下降 20.4%、选择性 MLP 本地重计算调用数下降 28.57%。实验 5 的结果为此前 TP=2 实测，复跑源码后续补充。

## 主要复跑入口

| 编号 | 实验 | 入口 |
|---|---|---|
| 1 | 前缀缓存开关 | [MindIE 缓存 A/B](experiment1-prefix-cache/run_prefix_cache_ab.sh) |
| 2 | 请求逐条 / 原生 batch | [Qwen TP=2 A/B](experiment2-collective-fusion/run_qwen_batch_ab.sh) |
| 3 | DAP 双微批 | 结果见[实验报告](已验证实验.md)及[结果归档](results/20261129-followup-evidence/) |
| 4 | 分块归约图 | 结果见[实验报告](已验证实验.md)及[结果归档](results/20261129-followup-evidence/) |
| 5 | 选择性 MLP 本地重计算 | [方法说明与已保存结果](experiment5-local-mlp-recomputation/README.md) |
