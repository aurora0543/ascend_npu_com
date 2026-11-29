# 实验 2：集合通信操作融合

## 目标

把模型图中可合并的多个小型集合通信操作合成较少的操作，降低启动、同步与调度开销。重点观察通信调用次数及总通信时间。

## 初步实现方案

先检查 Qwen2.5 TP 图中实际的通信调用和依赖关系。若存在相邻且语义兼容的操作，可在 ATB-Models 分支中做功能开关式修改，或实现自定义 ATB 操作。不要直接改写安装目录中的 MindIE/HCCL 二进制。

## 双卡 HCCL 打包融合代理实验（2026-11-28）

新增 [`benchmark_fusion.py`](benchmark_fusion.py)，在 TP=2 HCCL 上比较两次独立 AllReduce 与把两个等长张量打包为一次 AllReduce。3 次预热、10 次计时，FP16 输入；分别检查输出等于两 rank 输入和。时间包含 `torch.cat`/split，因此是打包方案的完整客户端成本：

| 每个张量大小 | 总 payload / rank | 调用数 2→1 | 分开中位数 | 打包中位数 | 变化 |
|---:|---:|---:|---:|---:|---:|
| 4 KiB | 4 KiB | 2→1 | 0.820 ms | 0.519 ms | -36.7% |
| 64 KiB | 64 KiB | 2→1 | 0.787 ms | 0.621 ms | -21.1% |
| 1 MiB | 1 MiB | 2→1 | 0.794 ms | 0.654 ms | -17.7% |

这是两个独立、互不依赖小张量的合成 AllReduce 代理，不代表 Qwen 图中存在这种节点，也没有减少逻辑 payload 字节；它证明 HCCL 上合并调用值得在模型图中寻找适用形状。结果仅 10 次，不替代完整重复和 profiler A/B。要作为模型优化，需要实际图节点匹配、输出精度检查和 MindIE 请求级复测。

另新增 [`benchmark_int8_reduce.py`](benchmark_int8_reduce.py) 验证通信压缩：双卡 HCCL 对 262,144 个元素做 FP16/INT8 AllReduce，定标 INT8 将每 rank payload 从 512 KiB 降至 256 KiB（-50%）；相对 FP16 参考的 max error 0.00103、relative RMSE 0.999%，通过 0.002 / 2% 预设阈值。该消息大小下 INT8 collective 用时更长（0.678 vs 0.594 ms），但确实减少传输字节，符合本项目优先验证通信量的目标。它尚未接入 Qwen，固定 scale 必须按模型层和负载校准，详情见 [`results/20261128-int8.md`](results/20261128-int8.md)。统一入口用 `--only 2-int8` 运行此压缩实验。

Qwen TP=2 实际图 A/B 已测 ATB 内置 FlashComm：1,600-token prefill 下输出 token 一致，但 HCCS 报告 payload 从 649.818 MB 增至 655.545 MB（+0.88%），不满足通信量目标。INT8 代理可减字节，但当前 ATB C++ Qwen 图没有现成 Python 插入点。

## 首轮实验

编写双 rank 确定性微基准，对原始操作序列和融合序列使用完全相同的输入张量。先验证输出数值，再比较调用次数、设备时间线和总耗时，之后才做模型 A/B。

## 本机可行性与当前状态

CANN、MindIE 和 ATB-Models 已安装。ATB-Models 的 `MatmulAllReducePass` 提供 Linear→AllReduce 融合，但只匹配无 bias Linear 且 LCCL。通过 Qwen request-scoped A/B 实际测试了 ATB FlashComm 融合路径，HCCS payload 上升 0.88%，不符合目标；现成模型路径已停止。INT8 HCCL 微基准可减少字节，但当前 Qwen C++ graph 没有 Python 插入点，尚未集成。

2026-11-28 的 FlashComm/Qwen 参数筛查历史结果记录在本 README 上文和[实验记录](../EXPERIMENT_NOTES.md)中。

## 判定标准

要求正确性通过，且 profiler 显示通信操作数量或暴露通信时间下降。模型端到端变快本身不能证明融合有效。

## 原生合批真实通信计数（2026-11-29）

Qwen2.5-7B TP=2 profiler 对两条各 10-token 输入、各生成 16-token 的请求做 separate/batch 对照。分开执行两个请求共 1,792 次 `hcom_allReduce` 和 64 次 `hcom_allGather`；原生合批一次执行为 896 次和 32 次，调用数各减半。两种方式 rank 0 trace payload 都为 25,115,648 B，输出一致。该结果测的是模型原生合批摊薄，不是自定义融合算子。摘录见 [`evidence/20261129/experiment2-collectives.txt`](../evidence/20261129/experiment2-collectives.txt)。

关闭 profiler 后按 separate/batch/batch/separate 交错三轮，每组 6 个样本。两个请求合计完成时间中位数为 1.546→0.777 秒（-49.7%），两条输出和各自 16-token 长度一致。原生 batch 调度使 collective 启动数下降一半、payload 不变；无 profiler 短测也显示两请求完成吞吐约提高一倍。时延摘录见 [`evidence/20261129/experiment2-no-profiler.txt`](../evidence/20261129/experiment2-no-profiler.txt)。
