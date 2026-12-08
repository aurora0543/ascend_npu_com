# 项目交接入口

交接日期：2026-12-08（用户时区 America/Los_Angeles）。仓库：`aurora0543/ascend_npu_com`；当前分支 `main`。本机目录 `/workspace/communication_optimization`。

**本轮已经结束：停止新实验、调研、开发，仅保存与交接。新任务不要自动启动任何脚本，不要重复已完成实验。本文记录当前状态和未完成事项，不是后续研究计划。** 模型权重只在本机，未上传Git；跨主机新任务不能假设权重和Ascend环境仍存在。

## 1. 阅读顺序与文档优先级

1. 本文：统一范围、整个项目状态、结果入口、准确的结论边界。
2. [权重优化结果索引](experiments/memory-optimization/METHOD_RESULTS.md)及本文第5–7节对应的**最终快照**。
3. [Qwen 7B服务矩阵报告](AIS_BENCH_50_REPORT.md)、[DeepSeek Distill 14B报告](experiments/ais-bench-50-deepseek-14b/REPORT.md)。这两份是不同模型，不得混算。
4. [项目README](README.md)：早期通信实验1–6、环境、工具说明；其单卡/PP等边界属于当时状态，不覆盖后来独立Transformers分层实现。
5. 显存目录的 `RESULTS.md`、`CONFIRMED_RESULTS.md`、`RESEARCH.md`、`MULTICARD_PLAN.md`、`WEIGHT_METHODS.md`、`CONTINUOUS_RUN.md` 是不同阶段的记录/方案，**含已被用户取消的计划和过时推断**。仅用于溯源；冲突时以本文、最终原始数据为准。`matrix.json`也不是最终状态总表。

详细文档不替代原始配置、status、逐请求数据。已有 `history/verified-*` 等是先前快照，可能含中断或未更新摘要；最终交接快照统一在：

[experiments/memory-optimization/history/handover-20261208/](experiments/memory-optimization/history/handover-20261208/)。

## 2. 研究目标和已确定的范围

项目最初研究双卡Ascend上的通信优化，随后完成7B/14B服务配置矩阵。最近收敛为：**固定多卡资源，解决模型在权重加载阶段因显存不足无法部署，通过优化完成模型加载、初始化和实际推理。** 重点是权重容量，不是部署后的KV容量。

当前四个方法：权重量化、CPU/NPU权重卸载、稀疏权重压缩、显存感知多卡切分。

用户明确的约束仍有效：

- 不增加硬件；每种方法内部模型、逐卡资源、请求负载保持一致；不同方法可用不同合理模型/场景。
- 不再扩展单卡，不再精细容量扫描，不做不必要长压测/大量重复；不研究KV量化、KV Swap、Prefix Cache等非权重容量方向。
- 不编译算子，不为人为显存数值反复改底层，不大规模重构。
- 分片/流式加载不等于最终驻留权重减少；若总权重超过全部NPU容量，单纯重新分配不能解决。
- Transformers跨卡逐层顺序执行不能叫TP并行；跨框架性能不能全归因于优化算法。
- 需保存真实加载/初始化/推理阶段证据、原始输出、权重字节数、各卡HBM/峰值、TTFT/TPOT/吞吐；修改数值的方法需任务准确率。
- 当前任务已经结束；没有后台继续运行的授权任务或新任务。

指标：早期服务矩阵用2秒TTFT/100ms TPOT；后续曾约定资源受限问答场景5秒TTFT/250ms TPOT、99%成功、95%联合达成。它们是**采集后的项目评价目标，不是行业标准，不用于过滤原始数据**。最新短任务容量试验不能当作稳态SLO认证。

## 3. 硬件、软件与模型

### 环境

- 两个逻辑NPU `0,1`，Ascend 310P3；npu-smi显示物理NPU编号32，芯片0/1，共享PCI地址。文中“双卡”指这两个逻辑设备，不保证两块独立物理板。
- npu-smi 25.5.0；设备总量约44,278/43,693 MiB，ACL/PyTorch口径约43.24/42.67 GiB。计量以原始byte为准，勿混用GB/GiB。
- CANN 9.0.1；MindIE service/LLM 3.1.0；ATB和ATB-Models按本机包配套，无额外可确认ATB版本号。
- Python 3.11；torch 2.9.0、torch-npu 2.9.0.post4、Transformers 4.46.3、Accelerate 0.34.2、msModelSlim **8.2.1**、safetensors 0.4.5、ModelScope 1.40.3。
- msModelSlim原8.2.0缺`anti_utils`二进制扩展，本轮升级8.2.1修复；系统包变更不包含在Git，需要新主机单独准备。没有重编算子。
- 宿主机内存看起来约502GiB，但**容器cgroup v1硬上限32GiB**，这是转换/CPU-offload约束。累计OOM kill计数为1，不可将历史累计值当作某次trial新OOM。
- 环境入口 [tools/setup_env.sh](tools/setup_env.sh)，CANN `/usr/local/Ascend/cann-9.0.1`，ATB `/usr/local/Ascend/nnal/atb`，ATB Models `/usr/local/Ascend/atb-models`，MindIE `/usr/local/Ascend/mindie/3.1.0/{mindie-service,mindie-llm}`。
- 完整环境/模型config快照：[environment_inventory.json](experiments/memory-optimization/history/handover-20261208/environment_inventory.json)。

### 本机模型（全部被Git忽略）

| 相对目录（均在 `models/`） | 用途/配置 |
|---|---|
| `Qwen2.5-7B-Instruct` | 早期7B通信/服务矩阵，FP16 |
| `DeepSeek-R1-Distill-Qwen-14B` | 下载的原始BF16源checkpoint |
| `DeepSeek-R1-Distill-Qwen-14B-FP16` | 转换后的14B基线；Qwen2ForCausalLM，48层，hidden5120，MLP13824，40 attention头、8 KV头，vocab152064 |
| `DeepSeek-R1-Distill-Qwen-14B-W8A8` | 真正量化，288个I8权重张量；embedding/lm_head/MLP down_proj等保留FP16。权重张量19,756,067,968 bytes=18.3993GiB |
| `DeepSeek-R1-Distill-Qwen-14B-W8A8C8` | 已生成但服务加载失败的探索产物；取消此方向，不应启动 |

FP16权重张量29,540,067,328 bytes=27.5113GiB。W8A8实际减少33.12%，**不是全部权重减半**。Checkpoint config中未必有`quantize`，ATB会读取实际量化描述；不要凭缺字段判断权重没量化。文件头计量、各dtype统计在最终快照 `single-preliminary/checkpoint_tensor_inventory.json`，模型元数据在各快照 `checkpoint_metadata/`。

## 4. 整个项目已经完成的早期工作

### 通信实验1–6

| 内容 | 当前结论与入口 |
|---|---|
| 实验1 Prefix Cache | 有实际A/B；TTFT中位数138.11→97.94ms；HCCL事件累计下降不等于通信链路速度提升。见[实验1](experiments/experiment1-prefix-cache/README.md)及history |
| 实验2 合批 | 有重复测量；两请求分开→合批耗时中位数38.281→18.909s，调用数减半，逻辑载荷未减。见[实验2](experiments/experiment2-collective-fusion/README.md) |
| 实验5 局部MLP重计算 | 通信调用/载荷下降，前向步骤时间上升，不能宣称端到端加速。见[实验5](experiments/experiment5-local-mlp-recomputation/README.md)及 `history/20261130T115912Z/run_summary.md` |
| 实验3 DAP | 单次预填充变慢；[说明](experiments/experiment3-dap-dual-microbatch/README.md) |
| 实验4 分块collective | 历史补丁/构建入口保留，现有对照无收益；本轮没有编译。见[说明](experiments/experiment4-chunked-collective/README.md) |
| 实验6 异步/双缓冲 | 历史记录不完整，通用采集器不含真正通信双缓冲实现；见[说明](experiments/experiment6-async-write-double-buffer/README.md) |

[附录](appendix/README.md)记录FlashComm、HCCL/零拷贝、拓扑等探索边界；[parallel补充](supplementary-parallel-strategy/README.md)只提供TP2基线，不是PP2实现；`supplementary-small-message-collectives/`保留小消息测试。`experiments/ais-bench-network-bottleneck-plan.md`是规划，不是已验证受限网卡实验。`doc/`保留目录，无新增实验结论。

### 服务矩阵（已完成，不重跑）

- [Qwen7B报告](AIS_BENCH_50_REPORT.md)：31/31有效轮，50并发、每轮50请求、128输出token；主档 `experiments/ais-bench-50-config-ab/history/20261207T173054Z/`。Prefix+batch三轮共150请求旧SLO全部达标，p95中位数TTFT1042.56ms、TPOT79.12ms。
- [DeepSeek14B报告](experiments/ais-bench-50-deepseek-14b/REPORT.md)：25/25有效轮，主档同上目录中的 `history/20261208T040550Z/`；[comparison.csv](experiments/ais-bench-50-deepseek-14b/comparison.csv)。Prefix+batch单轮p95 TTFT1828.19ms、TPOT136.55ms，旧联合SLO未达标。
- 服务矩阵“实验3–6”是配置替代方向，不等同于旧通信实验代码。映射和启动方式见[配置矩阵README](experiments/ais-bench-50-config-ab/README.md)。
- 早期DeepSeek错误alias曾导致Model not found，不是模型OOM；完整日志见其 `history/compatibility-baseline*`。

## 5. 最新多卡权重优化结果（最终结论边界）

**最终证据根目录**：`experiments/memory-optimization/history/handover-20261208/`。下表路径相对此根。

| 方法/场景 | 已验证结果 | 证据 |
|---|---|---|
| MindIE W8A8 TP2，约15.89GiB/卡 | 同HCCL120、KV1GiB、batch4及256输入/64输出：FP16初始化失败，W8A8服务ready且8/8推理成功；p95 TTFT484ms、TPOT72.6ms。不是稳态性能测试 | `capacity-scan-stopped/{fp16,w8a8}-tp2-16gib/`、`scan_results.json` |
| 更低容量FP16真实加载OOM | 约13.89GiB/卡，`load_weights`申请744MiB失败；W8A8同点加载通过但warmup失败 | `capacity-scan-stopped/{fp16,w8a8}-tp2-14gib/`，含vendor_logs |
| 量化任务精度 | GSM8K test固定前16题，与BoolQ校准分离；两组greedy同prompt。1024token截断并集题2/7在两组统一4096补测，最终FP16=W8A8=15/16=93.75%，均无截断，差0pp，Wilson95%区间71.7%–98.9%。小样本不证明无损 | **`weight-methods/quantization_quality_merged.json`**；基准正文 `dual-initial/{fp16,w8a8}-quality-reference/`；补测/策略 `weight-methods/quality_completion/`；题集及来源/hash `single-preliminary/datasets/` |
| 同框架多卡权重卸载 | 固定两卡约13GiB/卡、同FP16/请求；Transformers不卸载等层数基线加载OOM，Accelerate两卡9GiB常驻预算+CPU按需加载后完整输出正确答案，EOS14token。TTFT2.65s、TPOT5.29s、E2E71.42s，0.196token/s。层驻留约11/17/CPU20 | `weight-methods/offload-paired-{baseline,optimized}/`、`offload_paired_comparison.json` |
| 显存感知切分 | 固定两卡实际约9.864/26.936GiB，总容量充足；24/24层布局在NPU0加载OOM，8/40层布局成功完整输出同一正确答案EOS14token，无CPU/disk卸载，无量化。TTFT1.21s、TPOT7.66s、0.139token/s | `weight-methods/partition-v2-{equal,aware}/`、`partition_comparison.json` |
| W16A16SC | 310P3/300I Duo硬件、ATB压缩weight/index路径和预编译compressor具备；官方仅明确Qwen3-32B，本机验证矩阵列4卡，当前2逻辑NPU没有模型级验证。未下载约66GB稀疏源checkpoint、未转换/部署，不报告HBM或准确率收益 | [兼容性报告](experiments/memory-optimization/sparse_compatibility_report.md)、`weight-methods/sparse/`（官方文档、模型元数据、源码/二进制hash） |

**未完成，不能写成成功：**

- 量化严格目标“同一容量FP16权重加载OOM，而W8A8完成服务推理”仍有缺口：成功量化点的FP16是warmup失败；更低加载OOM点两者都不能完整初始化。不得拼接不同容量/通信配置，停止扫描后没有继续找极限。
- 卸载/切分均是**独立Transformers/Accelerate跨设备顺序层执行，不是TP、不是MindIE原生卸载服务**；没有HTTP serving初始化验证。它们已验证模型加载与实际短任务，不应扩大为生产服务性能结论。
- 卸载使用现成同步hooks；没有实现/验证异步预取、双缓冲加速，不要推断这些已存在。
- 有些早期卸载结果只截断出“I need to calculate”，不算完成答案；以最终paired-optimized和partition-v2-aware为准。
- 切分不改数值，浮点参数仍579个；峰值allocated约5.58/22.09GiB，npu-smi模型进程采样约6222/24879MiB，口径不同。卸载峰值allocated约8.58/8.77GiB。不得把显存预留进程算进模型 footprint。
- Quality解析为`####`数字/最后数字、未闭合思考或截断记错；不是完整官方GSM8K evaluation harness。16题、单任务限制需保留。1024和4096的两阶段解码预算是两组相同的截断补齐协议，不是全部16题一次统一4096运行。

### 单卡前期数据（仅保留，不扩展）

`single-preliminary/`：24GiB目标实际约23.92GiB，显式KV1；FP16权重加载OOM，W8A8冒烟16/16成功。8并发稳态前三轮272+264+264=800/800成功，p95 TTFT约1.28秒、TPOT139ms。第四轮已自动进入后用户要求停止，保留120条中断数据，不能算确认轮；第五轮没跑。顶层status为用户停止，不能据client被主动kill判定模型失败。见 `single-w8a8-stable8/collection_outcome.json` 和 `user_scope_change.json`。

旧单卡全HBM FP16可部署，50/50成功、运行时采样约35.9GB，故不能声称原生44GB硬件原先装不下。旧13/24GB名称和UTC目录沿用，不代表原生卡容量。

## 6. 代码、命令与结果追溯（仅说明，不自动执行）

所有命令历史路径以仓库根目录为cwd。运行前需Ascend环境；下列是复现索引，**本次交接没有执行这些命令**。

| 脚本 | 功能、记录的调用/相关路径 |
|---|---|
| `tools/setup_env.sh` / `tools/with_ascend_env.sh` | 环境声明；CPU卸载用 `experiments/memory-optimization/env_command.sh` 包装 |
| `experiments/ais-bench-50-config-ab/{profiles.py,run_profile.sh,summarize.py}` | 旧矩阵基准；本轮追加device IDs/concurrency参数，默认仍50。历史 `longrun.py` / `run_suite.sh`会起大量实验，不要自动运行 |
| `experiments/memory-optimization/service_trial.py` | 真实MindIE服务启动、物理HBM预留/存活监控、KV预算、进程组清理、vendor日志；trial `arguments.json`、`runtime_environment.json`、`mindie.json`保存完整条件 |
| `trial_env.sh` | 环境+NPU互斥锁；同名结果目录已有status时拒绝覆盖 |
| `workload.py` | 流式请求原文、server usage、TTFT/TPOT/E2E，采集不应用SLO；stream event不是精确单token ITL；server usage缺失会标明retokenize估计 |
| `reserve_npu_memory.py` | 外部tensor真实占用、每卡free-byte证据；不是更改设备总容量。支持不对称容量列表 |
| `transformers_offload.py` | Accelerate `device_map/max_memory`；auto=两NPU+CPU hooks；equal/aware=显式无CPU的层分配；`--answer-only`为同组对照统一添加已关闭思考前缀，不是标准聊天通用质量模式 |
| `offload_paired_short.sh` | 最终卸载有效对照命令：两卡 `--available-gib 13 --resident-gib 9`，baseline partition=equal，optimized=auto，`--requests 1 --output-tokens 32 --warmup-tokens 2 --answer-only` |
| `partition_multicard.sh` | 最终切分对照：`--devices 0,1 --available-gib-list 10,27 --resident-gib-list 8,24`，equal/aware，1请求16token上限，answer-only；实际EOS14token |
| `evaluate_quality.py` | canonical质量数据只读汇总；original16 + `--baseline-completion` / `--candidate-completion`按**prompt匹配**补测，不按重新编号拼接 |
| `quality_completion.sh` | 仅补测先前截断并集两题，4096；两组完成，勿重复 |
| `evaluate_performance.py` | 采集后才套项目SLO；不是测试停止条件 |
| `memory_summary.py` | 初版只针对NPU0+MindIE进程统计，不能直接泛化到多卡Transformers；最终多卡保留原始采样/参数分布 |
| `archive_verified.py` | 仅归档结果与checkpoint元数据，不推理；`.log`复制为`.txt`避免被Git忽略；排除权重、缓存、大型文件；每个快照有hash manifest |

典型MindIE实测调用（配置完整值以结果文件为准）：

```bash
bash experiments/memory-optimization/trial_env.sh \
  --devices 0,1 --available-gib 16 --kv-gib 1 --batch 4 \
  --seq-cap 768 --input-cap 384 --prefill-tokens 512 --output-tokens 64 \
  --model models/DeepSeek-R1-Distill-Qwen-14B-W8A8 \
  --result results/memory-capacity-scan/w8a8-tp2-16gib \
  --client-args --requests 8 --concurrency 4 --input-tokens 256 --output-tokens 64 --warmup 1
```

上例历史扫描设置`HCCL_BUFFSIZE=120`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`，两组一致；`runtime_environment.json`保存。该目录已经存在，**不要执行覆盖或复测**。

canonical质量汇总来源：

```text
baseline: results/memory-dual-verified/fp16-quality-reference/gsm8k16_r01_requests.jsonl
candidate: results/memory-dual-verified/w8a8-quality-reference/gsm8k16_r01_requests.jsonl
baseline-completion: results/memory-methods/quality_completion/FP16/completion_r01_requests.jsonl
candidate-completion: results/memory-methods/quality_completion/W8A8/completion_r01_requests.jsonl
canonical output: results/memory-methods/quantization_quality_merged.json
```

W8A8已生成，无需重新转换。历史转换使用本机ATB `examples.convert.model_slim.quantifier`：FP16源模型，`--w_bit 8 --a_bit 8 --disable_level L0 --device_type npu --part_file_size 1 --calib_file /usr/local/Ascend/atb-models/examples/convert/model_slim/boolq.jsonl`，disable_names为`lm_head`及48层`model.layers.{i}.mlp.down_proj`，`ASCEND_RT_VISIBLE_DEVICES=0,1`。分片保存绕过32GiB主机内存OOM；原始整段转换stdout没有完整单独归档，不能声称已有完整转换日志。成功checkpoint header/config/description、实际推理是后续验证证据。源BF16→FP16的实现参考`supplementary-parallel-strategy/prepare_fp16.py`与14B既有README，勿重新生成覆盖已有模型。

### 已取消/历史入口的风险

- `capacity_scan.py`主动退出并提示用户取消；`confirmation_sequence.sh`默认禁止历史单卡扩展；`c8_trial.sh`/`kv_swap_trial.sh`直接提示取消。
- `dual_card_sequence.sh`/`dual_card_followup.sh`/`run-24gb.sh`/`run.sh`/`weight_offload_multicard.sh`是旧探索入口，不代表当前授权。某些仍可执行，不能自动批量启动；旧`run-24gb.sh`名含TP2但device IDs可变，其目录名不保证真实拓扑。
- `patch_c8_order.py`只准备了apply/restore工具，**未执行apply**；本机Qwen2源码hash见environment inventory，无patch.json证据。不要为了C8继续改装包。

## 7. 已知失败、证据问题和不能重复误判的细节

- MindIE自动KV预算默认`total HBM×0.8−已占用`，外部预留会被再次扣除：旧FP16 warmup block=0不是物理权重OOM证明；`npuMemSize`是KV上限，不是整卡限额。最终对照显式KV预算。
- 13/14GiB量化模型曾权重加载通过，HCCL warmup设备内存初始化失败；日志有driver OOM。HCCL16试验是探索，不能与HCCL120扫描混算。
- MindIE daemon自己设process group：`start_new_session=True`导致`Failed to set process group errno1`；新service_trial对daemon用`process_group=0`。旧FP16质量服务不ready曾是此启动问题，不代表模型不支持。
- 服务退出后常见`Aborted (core dumped)`、`Invalid message length`等；必须看发生时段、原始请求成功和allocator日志，不把手动清理引起的IPC错误当推理故障。最终无服务存留。
- 早期共享内存孤儿曾影响多轮实验；只可用`cleanup_stale_shm.py`删除所属PID不存在的IPC，不能盲删活跃服务文件。
- 单卡8并发确认开始时有上一轮NPU静息残留约1.8GiB，外部预留后仍按实际free-byte锁定约24GiB；进程及预留单独计量，不能只看整卡用量。
- CPU卸载首轮需等待冷态算子执行；没有手工重新编译算子，CANN/PyTorch可能自行JIT特化。冷态/只有2token预热的后续时延，不是生产稳态吞吐。
- `results/memory-methods/quality_completion/paired_quality.json`曾被人工改成14题共同完成子集，scope措辞存在历史不一致，**不是最终质量总表**。只读`quantization_quality_merged.json`（16题、15/16）、原始逐请求和本文协议。`merge_quality_completion.py`使用预声明ID列表；canonical evaluator用prompt校验避免错配。
- `archive_verified.py`以前对相同归档路径增量复制不会清除旧文件，造成旧快照里可能同时有重命名前第四轮文件；本次新建`handover-20261208/`快照避免该问题。旧快照不删。
- 稀疏浮点压缩的I8容器是编码后的FP16稀疏值及index，不等于W8A8量化；只有model级NPU压缩执行、HBM与精度证据才可报告成功。本机未验证。

## 8. 文件布局和最终归档

```text
README.md / AIS_BENCH_50_REPORT.md    旧通信/7B服务矩阵入口
HANDOVER.md                         本文件：新任务统一入口
experiments/experiment1..6-*        旧通信代码与历史数据
experiments/ais-bench-50-config-ab/  7B/14B服务矩阵harness和全部history
experiments/ais-bench-50-deepseek-14b/ 14B报告、CSV、兼容性历史
experiments/memory-optimization/    独立权重优化脚本、阶段报告、history
.../history/handover-20261208/
  environment_inventory.json / trial_status_index.json / npu_shutdown.txt
  single-preliminary/               单卡前期证据，含GSM8K数据和输入hash
  dual-initial/                     13GiB探索、两组1024token质量参考
  capacity-scan-stopped/             已取消扫描，完整已完成/中断记录
  weight-methods/                    卸载、切分、质量补测、稀疏兼容证据
  early-runs/                       最早显存探索原始日志的可提交副本
models/                             本机权重，Git忽略
results/                            本机原始输出，Git忽略，未删除
resource/ / plots/ / tools/ / tests/ 旧分析与校验工具
supplementary-*/ / appendix/         补充基线与探索限制
```

原始`.log`位于本地`results/`及系统`/root/mindie/log/`、`/root/ascend/log/`；最终快照中`.log`内容复制为`.txt`，不改变源文件。各快照`evidence_manifest.json`列复制文件SHA256，`checkpoint_metadata/`仅有config/index/description/尺寸清单，**没有权重**。既有AISBench `.h5`/HTML历史保留；新快照以JSON/JSONL/TXT/CSV为主，模型、缓存、core、编译产物不入Git。

UTC时间目录与服务日志本机时间可能相差8小时。原始路径不重命名以免断链；以`*_unix`时间戳关联，不按目录名猜运行先后。

## 9. 交接时的工作区与同步状态

- 停止新实验/调研/开发；无正在跑的scan、trial、workload、卸载、NPU reserver、MindIE、ais_bench或torchrun进程；设备静息约1568/1410MiB，无运行进程。
- 文件写入稳定性、归档hash与Git排除范围已做交接检查；验证记录在最终快照的`handover_checks.json`。
- Git原先远端基线`874b4fc`（Add memory optimization experiments），之前`cfdf556`为14B矩阵；本次提交包括本轮所有必要代码、归档和本文。最终提交编号在本次Git历史及交接回复中，避免将自身提交hash循环写入同一提交。
- `origin=git@github.com:aurora0543/ascend_npu_com.git`，推送到`main`，完成后以`git ls-remote origin refs/heads/main`对照本地HEAD。无需PR。
- 本地模型、临时缓存、`results/`、系统安装环境没有上传。新的云端checkout可以读全部关键证据，但不能直接运行本机绝对路径；本轮不另建任务、不提供下一阶段计划。
