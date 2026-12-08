# 固定双卡下的权重加载容量研究


> 当前范围与结果优先阅读 [METHOD_RESULTS.md](METHOD_RESULTS.md)：不再扫描容量边界，不扩展单卡，不研究KV/Prefix方向。
本方案取代单卡扩展方向。单卡前三轮稳态数据仅保留为前期可行性证据，不作为后续研究主结果。KV Cache Swap 和 C8 修复已按用户要求取消。

## 主问题与验收边界

固定NPU0和NPU1两张310P3、固定每卡可用HBM预算，验证FP16在**权重加载阶段**发生物理显存分配OOM，再验证优化是否能在完全相同资源下完成权重加载和真实生成。KV预算失败、调度排队失败、warmup工作区OOM不能冒充权重加载OOM；API ready也不能替代实际推理完成。

主对照使用MindIE/ATB、同一14B模型、TP=2、每卡约13 GiB实际可用HBM。FP16权重张量共27.5113 GiB，理想均分后每卡13.7557 GiB，超过预算；混合W8A8共18.3993 GiB，每卡理想9.1996 GiB，留出上下文、通信、workspace和KV空间。13 GiB是人为构造的容量边界，不声称等价于原生13 GiB硬件；预留进程全程存活，保存每张卡的free-byte读数并采样。

全部试验固定两卡，禁止把单卡W8A8成功拿来替代双卡结论。两卡额外预留量按卡分别计算，容量公平比较以byte为准。FP16与W8A8使用同一KV/输入/输出/prefill/batch配置，采集阶段不按最终SLO过滤数据。

## 方法与证据要求

| 方法 | 后续处理 | 是否能减少最终常驻HBM |
|---|---|---|
| W8A8权重量化 | MindIE FP16 TP2 vs W8A8 TP2，固定两卡13 GiB；记录加载、实际输出、峰值、原始时延；量化质量单独对照 | 能；本模型约33.1%权重字节减少 |
| CPU/NPU部分权重卸载 | Transformers/Accelerate固定devices=[0,1]，两卡都实际执行非空层段，CPU保存剩余权重；记录device_map、两卡峰值和逐token输出 | 能；每次forward按需搬运，速度可能明显下降 |
| 分块/流式权重加载 | 区分加载时分片读入与推理时按层流式换入；后者复用现成Accelerate offload方案，不另造算法 | 单纯分片加载不能减少最终常驻HBM；只有与运行时卸载结合才可能突破最终容量 |
| 离线权重切分 | 核查310P3/Qwen2路径的受支持格式；若最终每卡权重仍超过13 GiB，不能宣称其突破容量，只能比较加载峰值/启动时间 | 一般只减少切分前完整副本或临时峰值，不改变各rank最终权重大小 |
| 显存感知多卡权重分配 | 现成device_map/max_memory按卡预算分配完整层，保留CPU回退；报告实际层分配和两卡执行，不能仅设置worldSize=2 | 分配不均时有帮助；如果总HBM低于全部权重字节，仍需量化或CPU卸载 |

Transformers后端与MindIE/ATB有不同算子和调度，容量可行性可并列报告，吞吐差异不能全归因于卸载算法。CPU-offload首轮只产生截断文本时，只能叫执行冒烟，不称任务完成或精度通过。

## 实验入口

```bash
bash experiments/memory-optimization/dual_card_sequence.sh
```

默认先跑FP16 TP2失败基线，再跑W8A8 TP2推理；日志在`results/memory-dual-verified/`，每组独立目录，禁止覆盖。质量对照继承此前固定GSM8K先导样本；可使用不受限HBM的FP16参考组，但它不计入受限容量成功组。

预期性能门槛只用于结果读完后的评价：按项目约定的5秒TTFT/250ms TPOT评估；主问题仍是两卡权重加载从OOM到可推理，不以缩短输入输出掩盖容量问题。

## 当前双卡结果（进行中）

- FP16 TP2、约13 GiB/卡：两rank在权重加载阶段实际NPU OOM，已归档。
- W8A8 TP2、相同容量：权重加载通过，但初次及短输出重试在HCCL warmup初始化设备内存时失败。驱动日志明确报HCCL内存分配失败；这不算部署成功。
- 正在用现有HCCL缓冲配置和运行时预算继续定位；若降低通信缓冲后W8A8可运行，应给FP16相同配置再次确认，避免混入额外配置因素。

## 容量边界扫描（最新优先）

不将13 GiB当作强制成功点。统一HCCL_BUFFSIZE=120 MiB、KV=1 GiB、TP=2、batch=4、256-token输入/64-token输出，对FP16和W8A8分别扫描每卡14/16/18/20/22/24 GiB实际可用HBM目标。第一次两组均成功后停止向上扫描，随后在最后失败/首次成功之间按0.5–1 GiB细化。最低容量只能报告为扫描分辨率下的区间，不能将一个成功点称作数学意义最低值。

- 权重加载阶段OOM：必须保留分配器错误、rank和申请大小；若报错来自warmup或HCCL，单独归类，不称权重加载失败。
- 服务初始化：记录API ready时间；失败保留HCCL/工作区错误及当时显存采样。
- 实际推理：固定8条请求、4并发及相同token长度，输出正文与server usage计数，所有请求成功才记该点部署成功。容量冒烟不等于稳态性能确认。
- 每个trial保留两张卡实际free bytes、通信环境和配置；两组采用相同通信设置，不针对13 GiB做底层改造。
- 探索性HCCL16试验不与统一HCCL120扫描混算。KV Swap/C8保持取消。

入口：`python3 experiments/memory-optimization/capacity_scan.py`，断点结果位于`results/memory-capacity-scan/scan_results.json`。已有trial不覆盖；细化扫描使用新的`--root`和`--capacities`。
