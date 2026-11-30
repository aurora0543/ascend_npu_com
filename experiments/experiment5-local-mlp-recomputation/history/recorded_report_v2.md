# 第二版：以有限 MLP 复制预算减少 MindIE TP 小消息通信

日期：2026-11-20。环境不变：CANN/ATB 9.0.1、MindIE LLM 3.1.0、310P3 逻辑设备 0/1、Qwen2.5-7B-Instruct FP16、全局 TP=2、Batch=1、32 GiB 容器，仍通过原 MindIE Service 的 1025 API 推理。

## 本版结果

**沿用第一版选择性 MLP 复制，已实际完成 4、8、16 层版本，最高将每 Rank 每 Decode Token 的 AllReduce 从 56 次减至 40 次，减少 28.57%。** 两个 Rank 的真实 HCCL 计数、159 个 Decode step 的逐层通信位置以及完整/分片权重维度均已核验。

这是“减少小消息通信和同步边界”的进展。计算成本、主机调用开销、容量压力、生成质量和端到端时延作为代价独立报告。不会用是否推理更快替代通信目标，也不会因为通信次数下降就声称所有开销下降。

| 实际运行配置 | AllReduce/Decode Token/Rank | 相对 56 次的减量 | 每 Rank 新增逻辑 FP16 权重 |
|---|---:|---:|---:|
| 原始 Baseline | 56 | — | 0 |
| 第一版：复制层 0–1 | 54 | 3.57% | 388.5 MiB |
| 第二版 R4：复制层 0–3 | **52** | **7.14%** | 777 MiB |
| 第二版 R8：复制层 0–7 | **48** | **14.29%** | 1554 MiB |
| 第二版 R16：复制层 0–15 | **40** | **28.57%** | 3108 MiB（约 3.04 GiB） |

第一版报告已按通信目标改写为 `REPORT_V1.md` 并冻结在 `versions/v1/`；第一版原报告、源码、二进制和补丁也保留，原始结果未被覆盖。第二版使用新的 `results/v2_*` 目录。

## 到底减少了什么

当前 Batch=1 Decode 的单次归约逻辑输入为 **3584 个 FP16 元素，即 7168 bytes（7 KiB）/Rank**。本版减少这种 AllReduce 的**调用次数和通信同步边界**，没有让保留的单次 AllReduce 消息变小，也没有调整 HCCL 参数。

R16 每个 Decode Token 删除 16 次这种归约，对应省去的 collective 逻辑输入为 112 KiB/Rank/Token。**这不是物理链路流量测量值**：协议、分步算法、Rank 数和拓扑决定实际传输字节。本文的“小气泡通信”仅指这些被删除的同步通信边界，未独立测量空闲流水线气泡、网络启动时延或协议开销。

保留的结构：28 个 Attention AllReduce 全部存在；R16 仍保留层 16–27 的 12 个 MLP AllReduce；其余模型结构和权重数值不变。只复制一部分 MLP，没有把整个模型复制到每张卡。

## 代码改造与硬性约束

执行方式与第一版相同：Python 按层加载完整权重，C++ 模型扩展按同一层列表构建无 MLP AllReduce 的原 ATB 子图。

- `src/selective_config.py`：统一解析层列表，校验重复、格式、0..27 范围和本版最多 16 层的预算。默认不设置变量则不启用。
- `modeling_qwen2_refactor.Qwen2Mlp`：只对选中层传入本地 `ParallelInfo(rank=0, group_size=1)`；完整 gate/up/down 权重来自原只读 checkpoint。
- `FlashQwen2ForCausalLM.init_ascend_weight`：检查所有层的实际 MLP TP 与列表一致，所有 Attention TP 恒为 2；保存两个 Rank 的分片审计、真实权重 shape、导入路径和图参数。
- `src/selective_qwen.cpp`：对选中层覆盖原虚函数 SetMlpParam，使 MLP down 的局部 worldSize=1；原 LinearParallel 进入 FusionLinear 分支，构图时不创建归约。模型全局 worldSize 仍为 2。
- 跨层列表进入 Prefill/Decode 两套图，必须重启服务切换，不能在已经构好的图上热改环境变量。

实例：R16 两个 Rank 的层 0–15 均为 packed gate/up `[37888,3584]`、down `[3584,18944]`；层 16–27 均为 `[18944,3584]`、`[3584,9472]`。所有 Attention 输出投影仍为 TP=2。两 Rank 的逐层参数和权重 shape 都已通过 `summarize_v2.py` 校验。

原数学语义、SiLU、归一化、残差连接和 `[tokens,3584]` Hidden States 布局沿用原 ATB 路径，不删除分片权重所必需的归约。FP16 GEMM 的求和次序可能不同，数值结果不承诺 bit-exact。

限制与第一版一致：关闭复制模式中未适配的 FlashComm，拒绝 LoRA/Dap/Speculate/SplitFuse/MC2/Lcoc 等未验证组合。系统安装目录、共享模型、全局 TP=2 和原 `config.json` 未修改。源码/库 ABI 仍对应安装版精确提交 `1c18b4b7b907b07025a79f9868c32a0f98c2a8a4`。

## 真实 HCCL 通信次数证据

本版重新采集 Baseline，并分别采集 R4/R8/R16。命令仍由 msprof 启动 `./bin/mindieservice_daemon`，`--task-time=on --hccl=on`。额外 `--ai-core=off` 关闭的是利用率计数器采集，真实 HCCL 与 HWTS task 时间仍采集；原始 sample.json 和 hwts 数据均保留。没有独立 microbenchmark。

各组固定同一输入，temperature=0、max_tokens=160、Batch=1。API usage 实际输出均为 160 Token，首 Token 来自 Prefill，故 **159 个 Decode step**。

| 配置 | Rank 0 Decode AllReduce | Rank 1 Decode AllReduce | 计算核对 |
|---|---:|---:|---|
| Baseline | 8904 | 8904 | 159 × 56 |
| R4 | 8268 | 8268 | 159 × 52 |
| R8 | 7632 | 7632 | 159 × 48 |
| R16 | 6360 | 6360 | 159 × 40 |

两 Rank 都逐层核验了这 159 步：选中层对应完整 down matmul 后无 MLP AllReduce，未选中层仍有，Attention o_proj 后仍各有一次。依据是真实 matmul 的输入 shape 和 HCCL 事件执行顺序，非仅凭代码或总数判断。

原始结果目录：

- `results/v2_baseline_profile/`
- `results/v2_r4_profile/`
- `results/v2_r8_profile/`
- `results/v2_r16_profile/`

每组 `prof/PROF*/host/sqlite/hccl.db` 为原始 HCCLOP/Task 表；`analysis/hccl_counts.json` 为两 Rank 计数；`analysis/*decode_allreduce.csv` 为逐事件导出；`analysis/*layer_trace.csv` 与 `layer_trace_summary.json` 为逐层定位证据。

## 设备侧与主机侧通信耗时

硬件采集尾部存在丢失的可能，因此所有新配置统一比较**前 128 个完整 Decode step**，边界由实际 LM-head AllGather 确定。设备区间由实际 HCCL master HWTS task 的最早起止时间形成，包含同步等待，不能等同于纯链路发送耗时。按 stream/task ID 和唯一有界时间候选关联，包含的区间均完整、无歧义，覆盖率文件单独保存。

R4 的 Rank 0 有 HCCL host 计数和完整逐层 trace，但没有采到 HWTS 数据，故其硬件时间写为“缺失”，**不拿 0 或推算值代替**。

| 配置 | Rank 0 设备累计区间 ms/Token | Rank 1 设备累计区间 ms/Token | Rank 0 host HCCL 区间 ms/Token | Rank 1 host HCCL 区间 ms/Token |
|---|---:|---:|---:|---:|
| 新 Baseline | 2.099 | 2.402 | 15.451 | 16.490 |
| R4 | 缺失 | 2.077 | 17.045 | 17.689 |
| R8 | 1.138 | 2.353 | 18.064 | 18.490 |
| R16 | 1.084 | 1.341 | 22.613 | 22.068 |

**结论：R16 在两个 Rank 都观察到设备侧累计区间下降；host 调用区间没有下降，反而增加。** 主机端的调用时间可能受异步队列、设备反压、同步与调度影响，不能把它直接当作网络协议启动时间。不能承诺“所有通信开销都减少”，也不能只报告更好看的那个 Rank。

本轮设备时长采样次数少，配置非随机交错，温度/后台导出/容器换页也有变化；这些时间变化不能全部因果归于取消的通信次数。**次数下降 28.57% 是结构性且已验证的；设备区间降幅是当前运行条件下的观测。** 第一版旧设备时长与新表不混成一组均值。

## 增加的计算成本

同样的 128 个完整 Decode step、每 Rank 对全 28 层 MLP 核心 matmul 累加：

| 配置 | Rank 0 gate/up＋down ms/Token | Rank 1 gate/up＋down ms/Token |
|---|---:|---:|
| Baseline | 32.989 | 32.937 |
| R4 | 缺失 | 37.217 |
| R8 | 42.318 | 42.248 |
| R16 | 51.729 | 51.481 |

仍是相同的 matmul 类型和相同 MLP 层数，但复制层的矩阵宽度翻倍，单次计算更重。Split/Swish/Mul 的逐项数据保留于 `analysis/*compute.json`。这些值是设备任务累计时长，不是把通信开销扣掉以后得到的推算。

## 真实 API 性能与生成回归

每个无 profiler 配置均运行同三类输入 × 两次，共 6 个 160 Token 请求；另运行三个 max_tokens=512、自然 EOS 的质量样例。

| 配置 | 平均 TPOT ms | 相对新 Baseline | 平均 E2E s | TTFT 中位数 ms |
|---|---:|---:|---:|---:|
| Baseline | 51.482 | — | 8.316 | 105.711 |
| R4 | 55.588 | +7.97% | 8.948 | 111.232 |
| R8 | 60.742 | +17.99% | 9.767 | 114.592 |
| R16 | 69.311 | +34.63% | 11.143 | 124.889 |

这些是通信减量的计算与系统代价，**不作为否定通信目标已达成的理由，也不隐去。** 当前两个 Rank 都做完整 MLP，复制范围越大，计算代价越明显。在本机这批样本中没有端到端加速。

无 profiler 运行目录：`v2_baseline_plain`、`v2_r4_plain_retry`、`v2_r8_plain`、`v2_r16_plain`。R4 首次启动因新 session 与服务 setpgid 冲突失败，重试修正启动器后完成；失败目录保留，未计入有效结果。

三种复制配置的六个性能请求、三个完整质量样例，输出文本和 API 返回的 Token 序列均与新 Baseline 一致。完整质量样例的实际 Token 数均为 **263、97、331**，均自然 stop，没有把截断结果冒充完整质量验证。

| 配置 | API 返回 Token logprob 最大绝对差 |
|---|---:|
| R4 | 0.0205078125 |
| R8 | 0.0234375 |
| R16 | 0.01953125 |

只比较 API 实际返回的选中 Token logprob，不是全词表 logits 对照。中文流式 UTF-8 场景可能出现 logprob 条目少于 usage（例如实际 160 Token 返回 158 条、实际 263 Token 返回 253 条），两者分别保留，实际 Token 数以 usage 为准。固定三个样例不是广泛质量基准，不能据此保证所有输入的生成序列完全相同。

## 显存与容量代价

每复制一个 MLP，每 Rank 增加 `3 × 3584 × 18944 × 2 × (1−1/2)` bytes，即 **194.25 MiB**。R16 每 Rank 多 3108 MiB；这项容量成本是确定的，不能用自动缓存后的总显存快照掩盖。

完成请求后的 npu-smi 总显存快照（MB 口径）：

| 配置 | NPU 0 | NPU 1 |
|---|---:|---:|
| Baseline | 35897 | 35447 |
| R4 | 35975 | 35525 |
| R8 | 35967 | 35518 |
| R16 | 35949 | 35502 |

服务保持 `npuMemSize=-1`，KV cache/allocator 自动使用可用显存，因此总量接近不代表没有复制成本；不同配置可能减少了可分配的 KV cache。**本轮未隔离测量最终 KV block 数，不声称并发/长上下文容量不变。** 当前 Batch=1 和已测输入长度/生成长度均启动、预热、推理成功，无 NPU OOM。

本轮以 1 秒间隔采样全容器 cgroup，包含启动与请求、排除其后的导出阶段。RSS 峰值：Baseline 24.02 GiB、R4 19.60 GiB、R8 19.73 GiB、R16 21.65 GiB；不能按此推断复制使主机内存下降，RSS 受不同阶段、回收、fork 和背景进程影响。cache-inclusive 的 usage 都触及/接近 32 GiB 限额，采样 swap 峰值约 0.79–0.91 GiB，说明存在回收/换页压力；原始 `host_memory.csv` 全部保留，不声称有宽裕的主机内存余量。

## 对未来“大模型单卡放不下、多卡或多服务器通信”的意义

本轮的推进方式没有更换技术路线：**用受限的 MLP 复制预算，换取更少的小消息 collective 和同步边界，其他参数保持分片。** 在模型确实必须多卡部署时，复制预算必须小于各 Rank 在模型、KV cache、峰值工作区之外的实际余量。

当前 Qwen2.5-7B 在这些设备上不构成“单卡一定放不下”的证明；没有多服务器实验，不能外推固定跨机收益。可迁移的是预算关系与图修改方式，不是直接复用 16 层这个数字：

`新增每 Rank 权重 = 选中层完整权重 × (1−1/TP)`。

每 Rank 可用额外容量给出可复制层数上限；删除一次 MLP collective 所需的权重代价随模型层宽增长。TP 更大时，原分片更小，复制同层相对增加的权重也更多。当前 Qwen2.5 各层 MLP 等宽，按层号扩大是可验证的容量梯度；本轮没有证据表明前 16 层是最佳时间收益位置。

详细容量约束与无推理的预算计算器见 `CAPACITY_MODEL.md` 和 `scripts/replication_budget.py`。计算器只做结构/容量估算，不替代 MindIE 实测，不是另一个通信 microbenchmark。

## 启动、回退与可复核交付

```bash
cd /workspace/tp_selective_replication
# 每次只运行一个服务；默认启用真实 msprof。
bash scripts/launch_variant.sh baseline
bash scripts/launch_variant.sh v1
bash scripts/launch_variant.sh r4
bash scripts/launch_variant.sh r8
bash scripts/launch_variant.sh r16
```

两次命令之间先停止前一服务。`PROFILE=0` 关闭采集，用于性能/质量。默认新建时间戳结果目录，不覆盖已有结果。v1 使用冻结的原始二层二进制和独立 overlay；r4/r8/r16 使用当前第二版扩展。

第二版仍默认仅复制 0、1，只有显式选择 preset 或环境层列表才扩大范围，不会悄悄把原启动扩为 16 层。baseline 清理复制变量/本项目 overlay，不加载扩展。原安装和服务配置的 SHA256 核验通过，模型文件未修改。实验后服务和 profiler 均已停止，保持最初无运行服务的状态。

最终汇总：`results/v2_summary.json`。执行 `python scripts/summarize_v2.py` 可核验：两个 Rank 的通信次数与逐层定位、完整硬件窗口、27 份复制版对 Baseline 的 API/质量输出（另有 9 份 Baseline 记录）比较、所有层的完整/分片权重维度。R4 Rank 0 设备缺失被明确保留，而非填充。
