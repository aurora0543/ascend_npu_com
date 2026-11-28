# 实验 2、3、4、6、7、8、9 执行计划

## 目标与统一判据

在现有双卡 Ascend 310P3、CANN 9.0.1、MindIE 3.1.0、Qwen2.5-7B FP16 环境中，验证通信优化是否带来可重复的通信收益，同时保证模型精度不变或变化可量化。沿用实验 1 的固定请求、服务启动/就绪探测、预热、CSV、服务日志和 msprof HCCL 采集方式；代码实验先做小规模确定性验证，通过后才运行模型 A/B。

“通信下降”分开报告三个指标：通信调用/字节数（实际通信量）、msprof collective 累计设备时间、通信暴露等待时间（关键路径）。融合可能降低调用次数但不减少字节；调度和重叠一般不减少实际字节，只可能减少暴露等待。不得把请求变快或异步 API 被调用当作通信下降证据。只有适用的通信指标在重复测量中稳定改善，才判定优化成立。

精度检查采用固定提示集合、固定解码参数和相同输出 token 上限。先检查输出 token 完全一致率，再报告任务级指标/差异；若 collective 或数值路径发生变化，另对可取得的张量输出作相对误差比较。性能组与精度组分开采集，避免 profiler 开销污染延迟。失败、无受支持开关或没有改善也记录为有效结论，不继续堆叠无证据的代码改动。

## 统一执行顺序

| 顺序 | 实验 | 首轮工作与进入条件 | 核心结果 |
|---|---|---|---|
| 0 | 公共基线 | 复用实验 1 的双卡 MindIE 服务和请求工具；固化模型、负载、设备映射、环境变量；分别做无 profiler 性能组和 msprof 通信组 | 每次运行目录、环境清单、请求 CSV、日志、HCCL 汇总、精度基线 |
| 1 | 实验 9：rank 局部性 | 采集 NPU PCIe/NUMA/CPU 拓扑与当前 rank 绑定。只有拓扑或启动器提供可控且受支持的两种放置时才做 A/B；否则以“本机双卡无法构造有效对照”结束 | rank→设备→CPU/NUMA 映射；collective 延迟分布；是否存在可比较的放置 |
| 2 | 实验 4：collective 算法 | 查本机 CANN/HCCL 文档与正式配置项，确认 Ring/Tree 等算法选择器是否真实可用。没有 selector 就停止原生 A/B；代理微基准单独标记，不能充当 MindIE/HCCL 结论 | 算法选择证据、消息大小扫描、正确性、median/P95；或明确的接口不可行记录 |
| 3 | 实验 3：通信优先级 | 用现有 TP=2 profiler 捕获一个代表性 prefill/decode 区间，检查通信提交、事件等待和依赖。仅当证据显示模型侧提交次序/流依赖造成可避免等待时，才试受控调度改动 | 暴露等待、通信/计算重叠比例、调用数、端到端时延、精度 |
| 4 | 实验 8：计算/通信重叠 | 复用实验 3 时间线定位独立计算区间；构造单 block/小图串行与双 stream 版本，先验证依赖、事件和输出，再跑模型 A/B | 重叠区间、暴露等待下降、collective 总时长与模型时延；报告实际字节未变（若如此） |
| 5 | 实验 6：异步双缓冲 | 复用实验 8 的可流水区间，只在第 n+1 块输入已就绪时预取；用 ping-pong 缓冲和 event 明确生命周期。验证无覆盖/竞态后再测完整推理 | 传输/计算重叠、暴露等待、峰值内存、正确性与精度 |
| 6 | 实验 7：分块 collective | 依据 profiler 导出的真实 TP 激活尺寸和安全切点，扫描少量对齐块大小（先 2–3 个候选）；同步测消息切分带来的额外启动成本，之后只保留最佳候选做服务 A/B | 每块大小的字节、调用次数、总通信时间、暴露等待、内存、精度 |
| 7 | 实验 2：集合通信融合 | 对真实 ATB 图做通信节点/输入输出/依赖清单。仅融合语义兼容、无中间消费者且 dtype/shape 一致的邻接操作；先微基准，再模型 A/B | 操作数、消息字节、设备时间线、数值误差；说明收益来自少启动还是少字节 |

此顺序先做低成本的拓扑和接口可行性筛查，再让昂贵的图级改动共享一份 profiler 依赖图。若实验 3/8/6/7/2 需要改 ATB-Models，先在仓库内维护补丁和配置，不直接热改系统安装目录；运行时使用单独工作副本/可回滚 overlay。

## 统一 A/B 协议

1. 每个 A/B 成对运行、交替顺序，固定 TP=2、设备 0,1、模型权重、提示集合、请求并发、输入/输出长度、缓存状态和环境变量。每组至少 5 次有效重复；先以一个短 profile 轮筛查，只有显示方向性收益才跑完整重复。
2. 每组独立保存配置快照、代码版本/补丁、环境变量、`npu-smi info`、rank 映射、服务日志、请求 CSV 和 profiler 原始目录。失败运行保留日志但不混进统计。MindIE 3.1.0 在本机 SIGTERM 服务退出时可能中止 Python transfer/recover 线程；确认已完成的请求和 profile 文件后，单独注明退出噪声，不计作模型正确性失败。
3. 性能用无 profiler 组的请求 TTFT/TPOT/总时延；通信用 profiler 组的同一 HCCL rank 数据，报告每类 collective 次数、累计设备时间及可取得的传输字节/暴露等待。不得跨 profiler 与非 profiler 组比较绝对时延。
4. 固定提示集做 token 一致率和任务级准确率；优化接受条件为目标通信指标中位数降低、重复测量方向一致、正确性检查通过且精度变化在预先声明阈值内。对没有字节/调用下降但隐藏等待的实验，结论明确写成“暴露通信等待下降”。
5. 提前停止条件：无可控开关/拓扑对照、正确性失败、通信目标指标无改善或额外调用/内存抵消收益。记录停止原因，避免耗时重复跑。

## 运行入口与产物

沿用 `experiment1-prefix-cache/run_prefix_cache_ab.sh` 已验证的 MindIE 启动、就绪推理探测、环境加载和退出清理逻辑。后续实现一个 Python 实验编排入口，按配置依次运行已具备实现的实验，支持 `--list`、`--only 9,4`、`--dry-run`、每实验超时、继续/停止策略和时间戳结果目录；Python 负责流程、参数、日志归档和汇总，不再复制多套 shell 脚本。底层确实需要 vendor 环境初始化时，仅保留一个薄启动层 source 官方环境并 `exec` Python。

统一结果目录建议为 `results/<run-id>/experiment-<id>/`，包含 `manifest.json`、A/B 配置、环境快照、日志、CSV、profiler 导出和 `analysis.md`。总汇总表至少包含实验、改动、重复次数、调用数/字节、collective 时间、暴露等待、TTFT/TPOT、token 一致率/任务精度、结论和限制。

## 当前已知约束

- 实验 1 已证明 MindIE 服务与双卡 TP=2 在本机可用；前缀缓存 A/B 可作为服务基准模板，但其 profiler 全程统计包含启动、预热和请求，无法直接归因单个请求。
- 仓库没有 ATB-Models 源码副本，系统安装目录有源码；更改应先复制到项目独立补丁/overlay，避免污染全局安装。
- 双卡机器固定拓扑，实验 9 是否能做有效对照取决于 PCIe/NUMA/CPU 亲和性及 MindIE rank 绑定能力。
- 实验 4 尚未确认本机存在公开算法选择器；不得把不同 payload 的曲线解释成算法切换。
- 分块、融合、异步和重叠的实测必须报告实际传输字节、调用数和暴露等待；不得把请求延迟替代通信数据。

本机主机有 4 个 NUMA 节点；`npu-smi` 对设备/PCI 映射有歧义，MindIE rank CPU 亲和性日志确认 rank 0/1 落在 NUMA2。Qwen TP profiler 的通信矩阵报告了 HCCS transport。ATB-Models 含融合 pass 扩展点，但模型用 C++ `qwen_QwenDecoderModel` 图；当前安装版没有可从 Python 注入 INT8 AllReduce、单 collective chunk size 或 per-node stream priority 的接口。FlashComm、LCOC、ASYNC_WRITE 已通过实际 Qwen 请求 A/B 检查。

## 本轮逐项执行进度（2026-11-28）

项目 1–12 的正式去留标记见 [实验去留表](EXPERIMENT_DECISIONS.md)。

| 实验 | 当前结论 |
|---|---|
| 9 | 已完成拓扑核查和 `BIND_CPU=1/0` 短 A/B。rank 0/1 均落在 NUMA2；Reduce_Inline profile 统计近似相同，没有通信收益证据。因只有 2 请求/组且 HCCL 汇总字段存在不一致，不追加重复数。详见实验9 README/results。 |
| 4 | 已检查本机源码/配置，没有 Ring/Tree 选择器；只切 HCCL/LCCL 后端不是算法对照，停止原生 A/B。 |
| 2 | 完成 Qwen TP=2 FlashComm 长 prefill A/B：输出一致，但 HCCS payload +0.88%，无收益，停止该模型路径。打包融合代理降低独立小 tensor 调用时延17.7%–36.7%。INT8 HCCL代理 payload -50%、relative RMSE 0.999%，但尚无 Qwen C++ graph 插入点。 |
| 3 | Qwen request-level LCOC on/off profile 字节相同、E2E相同，rank wait不一致；没有可控优先级 API，无收益，停止。 |
| 6 | Qwen ASYNC_WRITE path 输出一致但 HCCL payload 略增；async proxy比串行慢4.5%，无 TP 通信收益，停止。 |
| 7 | chunk proxy正确性通过，但 2/4/8块均比单次慢；Qwen C++ graph无 chunk-size hook，停止。 |
| 8 | Qwen FlashComm长prefill A/B payload +0.88%、profile E2E变慢；stream/event proxy也变慢，停止。 |

Qwen request-scoped profile 与模型 A/B 见[`experiment2-collective-fusion/results/qwen_tp2_ab_20261128.md`](experiment2-collective-fusion/results/qwen_tp2_ab_20261128.md)。`tools/run_proxy_experiments.py` 可复跑 2、7、8 的双 rank 代理。当前通过 Qwen 实测筛除了 FlashComm、LCOC、ASYNC_WRITE 三条路径；融合代理可降小消息调用时延，INT8代理能减payload，但这两者尚无 Qwen graph 插入实现，因此未报告为模型优化。
