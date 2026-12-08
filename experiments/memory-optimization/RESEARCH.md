# 显存受限部署方案核查


> 当前范围与结果优先阅读 [METHOD_RESULTS.md](METHOD_RESULTS.md)：不再扫描容量边界，不扩展单卡，不研究KV/Prefix方向。

> 研究范围更新：后续只验证固定双卡资源下的权重加载OOM与优化后实际推理。单卡前三轮为前期证据，不再扩展；KV Swap/C8修复已取消。最新方案见 [MULTICARD_PLAN.md](MULTICARD_PLAN.md)。
本文先回答“MindIE 现有能力能否让原本装不下的模型部署起来”，再决定后续实验矩阵。核查对象是当前环境的 MindIE 3.1.0、ATB-Models 和两张 Ascend 310P3；官方资料以 MindIE-LLM 文档仓库当前版本为参考，最终仍需以本机 3.1.0 安装包实际支持项为准。

**本轮只研究，不启动推理、量化或压测。下列修订优先于早期 RESULTS.md 的推断。** 官方仓库此次查询的 tree SHA 为 `ec48dcdccefa0fb0d8b48f6d967edd76aeea58c8`；master 文档不是本机版本的兼容性承诺。

## 必须先修正的证据问题

1. **现有 TP=2 失败不能证明物理显存装不下。** 本机 `generator.py:805` 的自动预算为 `total_mem × NPU_MEMORY_FRACTION − 已占用显存`，默认 fraction=0.8。18 GiB 外部预留也计入已占用，再减整卡约 20% 安全余量，可能令 KV 预算为负，尽管物理剩余显存足够。14B FP16 权重分到两卡后每卡约 14 GB，本来就有机会在 24 GB/卡内运行。未来应给 FP16 相同的合理配置调优机会，记录实际分配失败及所需字节；不能把一次默认预算失败称为权重容量证明。
2. **关键主实验必须回到单卡。** 固定 worldSize=1 和相同 24 GiB 物理可用容量，FP16 原始权重约 28 GiB，容量矛盾才明确。W8A8 约 18.4 GiB（混合保留部分 FP16），还需运行时、workspace 和 KV；它之前的单卡 warmup 也失败了，当前尚无单卡 24 GiB 成功结论。后续只允许统一范围内调 KV/preﬁll/batch 预算，不能用两卡量化成功替代单卡目标。
3. **C8 报错不是算子不支持的直接证明。** 本机 `flash_causal_qwen2.py:255` 在 need_nz 路径先 `del layer.attn`，然后在第260行调用 `register_layer_kvquant(layer)`；后者正要找该属性。因此“先注册 KV 参数、后释放 Python 层对象”是值得审查的小范围 Python 修复候选，不必编译算子。但官方 KV INT8 支持表仍只列 A2 和特定 70B/72B 模型，修正该顺序不能保证 310P3 的 C8 图/算子可执行；只能作为待验证兼容性修复，不能宣称已经支持。
4. **预算限制、外部预留、真实硬件容量分别记录。** `npuMemSize` 是 KV 上限，不是整卡 HBM 限额；`max_memory` 是权重分配计划，不是峰值硬约束。预留进程应在整个 trial 持续存活、采样并单独扣除显存，按卡调整预留量使剩余容量一致；报告统一 GiB 和 byte。预留进程意外退出的 trial 无效。
5. 早期每个并发点只有一批、每请求约154输入token和64输出token，无法代表长上下文、稳态流量或完整精度。16并发“较好”只适用于已测短负载，不能叫最大稳定并发。

## 结论先行

最直接且已有量化服务成功记录的路径是 **W8A8 权重量化 + 限制 KV cache 预算 + 调度 batch 控制**。它把模型权重本身压到较小体积，再控制运行时峰值。此前16并发数据为 TTFT p95 1.43 s、TPOT p95 97.8 ms，但“24 GB 物理容量证明”须按上述问题重新验证。

PagedAttention 和 KV block 管理已经是 ATB/MindIE 的服务执行路径，不是需要额外打开的“模型权重分页加载”。MindIE 的 CPU↔NPU swap 代码管理的是 KV cache block；它可以把缓存块换到 CPU 内存，不能在不改模型执行流程的情况下把 Transformer 层权重逐层换入换出。把这两个概念混在一起会高估显存节省效果。

## 各方案的真实支持边界

| 方案 | 当前能否用 | 能解决什么 | 主要限制 |
|---|---|---|---|
| W8A8 权重量化 | **能，已完成转换和服务实测** | 直接降低权重占用，并降低 MatMul 存储/计算成本 | 需要离线校准和匹配的量化权重；精度必须另测。 |
| KV Cache INT8/C8 | **当前 checkpoint 不兼容** | 把 K/V cache 从 FP16 压到 8 bit，降低长上下文和高并发的 KV 占用 | 官方支持列表限定 Atlas 800I A2、LLaMA3.1-70B/Qwen2-72B/Qwen2.5-72B-Instruct、FP16，并要求 W8A8；当前 DeepSeek-R1-Distill-Qwen-14B 不在列表。我们生成 C8 文件后在 MindIE 3.1.0 的 Qwen2 ATB 路径报 `register_layer_kvquant failed`。 |
| PagedAttention | **已由运行时使用，不能做开关 A/B** | 按 block 管理 KV，减少不同长度请求的碎片浪费 | `cacheBlockSize` 只改变 block 大小；不负责权重分页或逐层加载。 |
| Prefix Cache | **能，已实测** | 跨 session 复用相同前缀的 KV，降低重复 prefill 和部分 KV 占用 | 公共前缀 token 数至少达到一个 block；必须使用相同 token 前缀。 |
| KV Cache 池化/DRAM 扩展 | **理论可用，当前环境未安装后端** | Prefix Cache 的缓存可扩展到 DRAM，减少片上缓存容量限制 | 必须同时开启 Prefix Cache，并安装/运行池化后端（如 Mooncake）；Mooncake Ascend Direct 安装需要编译外部组件，超出本轮“不编译底层”的约束。池化主要扩展前缀缓存，不会把模型权重放到 DRAM。 |
| CPU↔NPU KV swap | **已有源码和服务配置入口，待验证触发** | KV block 在 NPU 与 CPU 间换入换出，缓解 KV cache 峰值 | 官方参数说明要求 `cpuMemSize>0` 搭配 `maxPreemptCount>0` 开抢占；配置候选如 CPU KV=2 GiB、maxPreemptCount=1，不能仅凭开启就认定发生 swap，应记录 H2D/D2H block 计数及调度日志。它不能单独让 FP16 权重装入24 GiB。 |
| `cpuMemSize` / `npuMemSize` | **能设置，但含义有限** | 主要控制 KV cache 的 CPU/NPU 预算；`npuMemSize` 可避免自动 warmup 过度分配 | 不是通用 Transformer 权重 offload 开关。将它改大/改小不能证明权重在 CPU/NPU 之间分层。 |
| 权重离线切分 | **当前硬件/模型不适用** | 预先按并行策略切分权重，降低加载时完整权重驻留和切分开销 | 官方文档限定 DeepSeek-R1/V3 和 Atlas 800I A2 双机或 800I A3 超节点；当前是 Distill Qwen2 + 310P3。它优化加载，不等于运行时逐层卸载。 |
| Layerwise disaggregated | **有代码路径，但不是单机权重换页方案** | 把层段分配给 edge/cloud 角色，按层段执行和传输 | 需要 master/slave 角色、专用数据/控制端口、匹配设备数和模型支持；当前两卡单服务 TP=2 没有现成的单机 CPU offload 配置。 |
| 动态 batch / SLO 调度 | **能，建议继续测** | 在 TTFT、TPOT、吞吐之间动态取舍，控制片上 KV 压力 | 官方 SLO 调度优化限定部分硬件/PD 场景；当前可先使用普通 `maxBatchSize`、prefill 预算，不把高级 SLO 插件当作 310P3 已验证能力。 |

## “分块加载 Transformer 权重”是否能只改配置实现

在当前安装包里没有找到面向 Standard Qwen2 服务的通用 `weight_offload=true`、`cpu_weight_budget` 或 `layer_swap` 配置。ATB 的 Qwen2 源码有 `layerwise_disaggregated` 和 `load_list` 分支，但那是 layerwise disaggregation 执行图：模型被拆到不同角色/设备，服务通过 layerwise master/slave 传输中间结果。它不是在一张卡上完成“加载第 1 层、卸载第 1 层、再加载第 2 层”的流水线。

**用户描述的机制已有现成实现：Transformers + Accelerate CPU offload。** 官方 Big Model Inference 文档明确说明，CPU保存的权重会在该层 forward 前搬到执行设备，forward 后清除；可通过 `load_checkpoint_and_dispatch`/`device_map`/`max_memory` 分配驻留层，或用 `cpu_offload`/`cpu_offload_with_hook` 管理卸载。不需要提出新算法或编译算子。当前安装的 Accelerate 含这些函数；其 NPU device map 和 Qwen2 FP16 算子在310P3的兼容性仍待验证。建议只卸载部分 decoder 层以减少每个decode步搬运量，并为KV和workspace预留显存。

这条候选属于 **Transformers 推理对照**，不能直接把 hook 套进 ATB 权重图：ATB 会打包权重并绑定图，未必逐个调用 PyTorch 子模块 forward，普通 hook 可能不会触发。只改 `backendType=torch` 也不等于已接入 Hugging Face offload，需要核查服务 wrapper 的输入、KV布局和调度接口。先用独立 Transformers 脚本证明单卡容量可行；若服务接入需要广泛修改，则按用户范围停止在独立后端对照，并明确区分框架性能。

因此，按当前约束可以做的显存优化优先级是：

1. **W8A8 权重**，再配合小 `maxPrefillTokens`、合理 `maxBatchSize` 和显式 `npuMemSize`；这是当前已验证的“原来受限显存装不下，优化后装得下”。
2. **Prefix Cache**，在真实重复前缀流量下测命中率、TTFT 和 KV 占用；它降低重复计算和缓存需求，但不减少模型权重。
3. **KV block CPU swap 或 KV pool**，先确认 3.1.0 的服务启动参数和后端是否暴露；它们只适合把 KV 压力转移到 CPU/DRAM，不能替代权重量化。
4. **KV C8**，当前模型/平台组合按官方支持矩阵应标为不适用；除非更换官方支持的模型或升级到明确支持该组合的版本，否则不投入更多伪配置尝试。
5. **Layerwise disaggregation/离线权重切分**，作为硬件和部署拓扑变化后的专项实验，不作为当前 310P3 两卡单服务的简单配置优化。

## 建议采用的服务指标

固定 2 秒 TTFT、100 ms TPOT 不适合作为唯一门槛，因为它们取决于 prompt 长度、输出长度、并发和硬件。建议每个 profile 在相同 workload 下报告：

- **部署能力**：服务是否完成 warmup、首个请求成功、连续请求成功率、峰值 NPU HBM、KV cache NPU/CPU 分配量、启动时间。
- **交互时延**：TTFT p50/p95/p99、ITL/TPOT p50/p95/p99、E2E p50/p95；TPOT 和 ITL 要同时保留，避免把首 token 排队时间混入流式输出速度。
- **吞吐和容量**：请求吞吐（req/s）、输出 token 吞吐（token/s）、在 95% 请求成功率下的最大稳定并发、排队时间和拒绝/超时率。
- **优化代价**：相对 FP16 或未优化基线的 TTFT/TPOT 回退比例、吞吐变化、峰值显存节省比例、量化输出一致性和标注任务准确率。

建议将应用场景固定为“本地资源受限的异步问答/文档助手”，**预先采用 TTFT p95≤5秒、TPOT p95≤250ms、请求成功率≥99%**，并报告同一请求同时通过两项时延的比例≥95%。这些是本项目的工程目标，不是资料规定的行业标准；250ms意味着约4 token/s，能容忍较慢流式生成，5秒覆盖排队与prefill。64/256输出token分开测；256输出token的E2E另设p95≤90秒并报告实测。若用户场景要求实时交互，应另用更严格目标，不把两个场景混为一组。

不再固定45或50并发，而测1/4/8/16/24/32/45的性能曲线；主指标为**满足上述SLO的最大稳定并发、goodput和显存峰值**。goodput按满足目标的成功请求数除以同一测量窗口计算。稳定性每个确认点至少5轮、每轮至少200请求且持续至少5分钟；测试点数量不足时不宣称最大容量，所有失败纳入分母。调参用独立开发负载，确认负载锁定配置；输入token长度256/1024/长上下文分别统计，不混算p95。并发闭环测试与固定到达率的排队测试分开，避免只发一批并发请求就当成稳态服务。

量化质量用与校准集分离的有标注任务集，报告FP16和W8A8准确率、差值、样本量和置信区间；首版可约定准确率下降≤2个百分点，若置信区间无法排除更大下降则标记不确定。固定greedy输出一致性作为补充，不能替代任务准确率。容量实验与性能实验保持相同任务语义，避免缩短输入、输出后把收益全归因于量化。

## 资料依据

- [MindIE-LLM KV Cache INT8](https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/kv_cache_int8.md)：支持平台、模型列表和 C8 权重描述。
- [MindIE-LLM KV Cache 池化](https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/kv_cache_pool.md)：DRAM 池化、Prefix Cache 依赖和后端要求。
- [MindIE-LLM Prefix Cache](https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/prefix_cache.md)：支持模型、block 命中条件和插件配置。
- [MindIE-LLM 权重离线切分](https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/offline_weight_partitioning.md)：支持模型和硬件拓扑限制。
- [MindIE-LLM SLO 调度优化](https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/slo_aware_scheduling_optimization.md)：TTFT/TPOT 感知调度和动态 batch 的适用场景。
- [MindIE-LLM 异步调度](https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/asynchronous_scheduling.md)：CPU/NPU 调度重叠和限制。
- [MindIE-LLM 服务参数](https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/user_manual/service_parameter_configuration.md)：`cpuMemSize`、`npuMemSize`、`maxPreemptCount`及默认0.8显存比例。
- [Accelerate Big Model Inference](https://huggingface.co/docs/accelerate/concept_guides/big_model_inference)：层级CPU权重offload和device map；NPU兼容性需另核对。
- [Anyscale LLM latency and throughput metrics](https://docs.anyscale.com/llm/serving/benchmarking/metrics)：按交互/批量场景选择TTFT、ITL/TPOT、吞吐，文档不提供适用于所有场景的统一阈值。

