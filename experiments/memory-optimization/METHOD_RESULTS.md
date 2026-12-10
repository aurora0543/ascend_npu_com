# 模型部署容量优化：结果索引

运行时缓存实验单独汇总于 [RUNTIME_RESULTS.md](RUNTIME_RESULTS.md)，包括Paged KV Cache的实现边界和14B Prefix Cache A/B；两部分的指标不混为权重容量收益。

部署容量部分包含权重量化、CPU/NPU权重卸载和显存感知切分；稀疏权重压缩仅保留兼容性核查。运行时缓存部分单独按 [RUNTIME_RESULTS.md](RUNTIME_RESULTS.md) 记录。没有扩展7B或进行显存边界扫描。

## 权重量化

- 权重实际张量：FP16 27.5113 GiB，混合W8A8 18.3993 GiB，减少33.12%；后者288个I8张量，部分权重保持FP16。
- 已有双卡TP2配对容量点：约15.89 GiB/卡，HCCL120、KV1 GiB、batch4，FP16初始化失败，W8A8 8/8推理成功。TTFT p95 484 ms、TPOT p95 72.6 ms。更低容量FP16 load_weights OOM与这组容量不同，不能混用为严格同条件证明。
- 精度先导：同一GSM8K测试集前16题、相同prompt/greedy/1024输出上限，FP16及W8A8均14/16，准确率87.5%；95% Wilson区间约64.0%–96.5%。各一题截断，截断题不同；两组都将对截断并集（原题2、7）统一4096预算补测，避免输出预算污染评价。输出全文不一致不等于任务准确率退化。

## CPU/NPU权重卸载

MindIE/ATB标准Qwen2未发现可直接配置的通用权重CPU offload。独立Transformers/Accelerate实现固定两NPU、每卡约13 GiB物理可用、每卡9 GiB权重驻留预算，剩余CPU权重通过现成hook按需装载。两卡都有模型层；名称为顺序模型分层执行，不是TP2。分片checkpoint加载与运行期CPU按需搬运有日志、device_map、双卡采样与输出记录。同步版本正在验证；尚无异步预取/双缓冲收益数据。

## 稀疏压缩

见[sparse_compatibility_report.md](sparse_compatibility_report.md)。硬件和预编译组件具备，但唯一明确受支持模型Qwen3-32B的安装包验证拓扑为4卡，本机2卡缺少已验证部署依据；未下载/转换66 GB稀疏未压缩checkpoint来碰运气。没有NPU压缩执行实测，不能报告显存收益或精度。已保存官方指南、发布者元数据和本机实现hash。

## 显存感知切分

独立场景：两卡可用容量约10/27 GiB，总容量大于27.51 GiB FP16权重。相同模型与请求，等层数分配让小容量卡局部OOM；感知布局让该卡只驻留8层，剩余40层在大容量卡。两组不含CPU/disk权重，不量化，不改变数值。此方案使用Transformers模型分层，非TP通信算法；只有实际加载和推理结果才能确认修复。

## 新增有效切分结果

两卡实际空闲量约9.864/26.936 GiB（等层数基线）与9.867/26.933 GiB（感知布局），总容量都足够容纳27.511 GiB FP16权重。24/24层基线在NPU0加载OOM；8/40层优化加载并推理成功，完整输出“The numeric answer to 2 + 3 is 5.”，EOS结束，14token。无CPU/disk权重，全部参数仍FP16。PyTorch峰值allocated分别5,993,199,616及23,716,510,720 bytes。TTFT1.21秒、TPOT7.66秒、单请求0.139token/s；包含冷态算子执行开销，不作为吞吐收益。结果和device_map见`history/weight-methods-20261208/partition_comparison.json`。

### 量化质量补齐

同一测试集16题、prompt和greedy参数固定。两组1024token截断并集为题2/7，对两组统一4096token上限重做这两题，全部EOS正常结束。最终FP16=15/16、W8A8=15/16，准确率均93.75%，配对差值0个百分点，95%Wilson区间71.7%–98.9%；小样本无法证明细小精度损失不存在。分段预算策略按截断而非正确率选题，所有原始结果保留。`quantization_quality_merged.json`按prompt匹配补测而非按重新编号，避免错配。

### 完整卸载配对结果

同一Transformers后端、同两卡约13GiB可用、同FP16模型、同prompt和解码：不卸载等层数基线加载OOM；两卡9GiB常驻预算加CPU按需权重成功返回完整答案“The numeric answer to 2 + 3 is 5.”，EOS结束14token。TTFT2.65秒，TPOT5.29秒，E2E71.42秒，单请求输出0.196token/s。NPU0/1峰值allocated约8.58/8.77GiB。该独立推理后端没有HTTP服务初始化验证，不能称MindIE服务部署成功；已经验证模型加载和实际任务完成。异步预取/双缓冲尚未实现，现成同步卸载的代价很大。见`offload_paired_comparison.json`。

## 容量和逐卡显存指标核对

下表来自已归档的原始容量试验；“可用”指启动预留建立后、服务启动前每卡实际free bytes，“峰值”指`npu-smi`整卡采样峰值。数值属于各自试验条件，不能将不同容量点拼成同条件对照。

| 方法/试验 | 优化前后部署与推理 | 权重容量 | 启动前每卡可用HBM | 逐卡加载/运行峰值 | 推理性能与精度 |
|---|---|---|---|---|---|
| W8A8 TP2，约14 GiB/卡可用 | FP16在权重加载阶段OOM；该点没有W8A8成功推理的配对记录 | FP16 27.5113 GiB；混合W8A8 18.3993 GiB，减少33.12% | FP16 NPU0/1约13.90/13.89 GiB | FP16失败采样峰值NPU0/1 44,278/30,097 MB；同点W8A8峰值缺失 | FP16无推理指标（不可执行）；不计算该点性能代价 |
| W8A8 TP2，约16 GiB/卡可用 | FP16服务初始化失败；W8A8完成8/8请求 | 同上 | FP16约15.897/15.893 GiB；W8A8约15.899/15.893 GiB | W8A8 `npu-smi`加载至ready峰值NPU0/1 40,355/39,728 MB；ready后推理窗口采样峰值相同。FP16失败峰值不代表可部署占用 | W8A8 TTFT p95 484.0 ms、TPOT p95 72.6 ms、53.1 output token/s；FP16不可执行。独立质量参考为GSM8K 15/16 vs 15/16，样本仅16题 |
| CPU/NPU卸载（Transformers/Accelerate） | 等层基线加载OOM；卸载后完成短任务 | FP16数值不变；权重分置NPU和CPU | 两组NPU0/1均约12.88/12.88 GiB | 卸载组PyTorch inference peak allocated NPU0/1约8,791/8,981 MiB；整卡分阶段加载峰值未采集 | TTFT 2.65 s、TPOT 5.29 s；完整答案EOS结束。非MindIE服务 |
| 显存感知切分（Transformers顺序层执行） | 等层24/24加载布局在NPU0 OOM；8/40层布局加载并完成短任务 | FP16数值不变；全部权重仍在两卡 | 两组约9.87/26.94 GiB | 感知布局PyTorch inference peak allocated NPU0/1约5,716/22,618 MiB；整卡分阶段加载峰值未采集 | TTFT 1.21 s、TPOT 7.66 s；单请求冷态结果，不作为吞吐收益 |

整卡采样包含驱动、服务和其他HBM分配；PyTorch `max_memory_allocated`只表示本试验进程的分配峰值，两者口径不同。当前量化的关键缺项是同一可用显存点上“FP16权重加载OOM、W8A8完成推理”的严格配对，以及量化运行按load/inference拆分的逐卡峰值。16 GiB点FP16属于初始化失败，不能改写为权重加载OOM。无法部署的配置没有TTFT/TPOT，统一标记为不可执行。

## 未完成/不应夸大的部分

1. W8A8同条件完整推理已具备，但其配对FP16在该容量点是warmup失败；严格“FP16权重加载OOM而W8A8全流程成功”的同容量服务对照仍未补齐。没有把不同容量的两组拼成结论；按停止扫描要求不再搜索边界。
2. GSM8K只有16题先导集，不能据此声称完整基准精度无损。
3. 卸载与切分只验证短任务的独立Transformers推理；没有MindIE/ATB原生卸载服务或异步流水线收益。
4. W16A16SC只有组件/兼容性证据，无本机双卡压缩部署或准确率测量；已及时转向其他可行方法。
