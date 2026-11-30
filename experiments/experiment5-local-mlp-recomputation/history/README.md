# 实验 5 历史资料索引

本目录包含不同时间、不同实现版本的测量摘要。不要把它们当作一次连续采集，也不要混算均值。

## 第二版 MindIE 实测（主参考）

- [完整报告](recorded_report_v2.md)：权重复制范围、HCCL 调用计数、设备/host 时间、计算代价、请求性能、质量和容量限制。
- [机器可读结果](v2_summary.json)：Baseline、R4、R8、R16 四种配置。
- [逐 rank profiler 汇总](profiles/) 和[核验记录](evidence/v2_verification.txt)。
- [质量对照](quality_comparison.json)。

这批归档证明 R16 的 AllReduce 调用次数减少；设备累计区间在两个 rank 均下降，host HCCL 调用区间则增加。报告中的设备测量是有限样本观测，不代表所有通信时间口径都改善。

## 较早摘要与合并说明

- [experiment_summary.md](experiment_summary.md) 将早期 V1 和第二版配置放在同一表中，列明的数据来自不同版本。
- [summary.json](summary.json) 是早期机器可读汇总，含不同的性能与质量记录；不要将其覆盖或并入 `v2_summary.json`。
- [容量模型](capacity_model.md) 是公式和预算边界，不是 profiler 实测。

## 当前可运行入口

当前仓库的 [`../run.py`](../run.py) 和 [`../run_ab.sh`](../run_ab.sh) 是 PyTorch/HCCL 重建实现。历史报告来自 MindIE Service。重建入口得到的新结果必须用自己的 profiler 记录，不可继承本目录中的历史时间。
