# 单卡24 GiB确认记录


> 研究范围更新：后续只验证固定双卡资源下的权重加载OOM与优化后实际推理。单卡前三轮为前期证据，不再扩展；KV Swap/C8修复已取消。最新方案见 [MULTICARD_PLAN.md](MULTICARD_PLAN.md)。
本页记录本轮持续执行的真实结果；最终统计仍待稳态和质量流程完成。新测试采集不以SLO作为截断或筛选条件。

## 已确认的单卡容量对照

相同NPU0、worldSize=1、显式1 GiB KV预算、batch上限4、相同输入/序列/输出上限。独立预留进程启动后，由设备内存接口测得模型启动前可用显存分别为23.92083 GiB（FP16）和23.92070 GiB（W8A8），差异小于1 MiB。

- FP16：权重加载阶段出现真实分配OOM。日志显示已分配23.14 GiB，剩余198.30 MiB，再申请272 MiB失败。由于KV预算显式为1，这不是先前自动KV预算为负造成的warmup失败。确认错误后结束失败服务以释放资源，未等待其启动超时。
- W8A8：服务启动并完成16/16请求；每条输入256 token、输出64 token，全部来自服务端usage。TTFT p95 248.44 ms，TPOT p95 118.32 ms。这是冒烟结果，不是稳态容量上限。
- 文件头核验：FP16实际张量27.5113 GiB，混合W8A8张量18.3993 GiB，权重字节数减少33.12%。量化确实包含288个I8张量，部分层保留FP16；不能宣称所有权重减半。

原始记录：`results/memory-verified/single-fp16-kv1-control/`、`single-w8a8-kv1-v3/`及`capacity_proof.json`。已复制为 `history/verified-20261208/` 中的可发布证据，包含哈希清单；运行中阶段归档为快照，完成后会更新。

## 现成CPU权重卸载

使用Transformers/Accelerate的device_map将部分decoder层、norm及lm_head置于CPU，其余层在NPU。属于独立Transformers后端，不能称为MindIE配置优化或与ATB吞吐做公平算法比较。

- 第一轮16 GiB权重驻留预算：模型加载成功，但约12分钟没有完成首条32-token生成；为限制排查时间手动停止，标记`stopped_no_output`。
- 第二轮18 GiB驻留预算：生成4个token成功，原文为`I need to calculate`，尚不是完整答案。首token32.13秒，后续平均7.48秒/token。只能证明按需权重执行路径可工作，不能据此称为满足交互服务要求或质量合格。
- 第二轮采样模型进程峰值20,468 MiB（19.99 GiB），PyTorch peak allocated为19,183,110,656 bytes（17.87 GiB）；两者统计口径不同，均保留。精确的预留前后byte和采样原文也保留，不能将`max_memory`分配计划当成运行时HBM硬上限。

## 确认流程

W8A8单卡配置为显式1 GiB KV、batch上限8、序列上限768，物理预留仍按约24 GiB实际空闲量建立。性能负载固定256输入token、64输出token，8并发、5轮，每轮至少200请求且至少300秒。之后使用与BoolQ校准集分离的GSM8K测试集固定前16题，输出上限256，greedy采样，按配对FP16参考组比较；截断/失败记错，置信区间必须保留。16题仅为先导数据，无法证明准确率下降小于2个百分点。

最终SLO仅在采集后用`evaluate_performance.py`评估：TTFT≤5秒、TPOT≤250ms，请求成功率≥99%、联合达成率≥95%。同时保留原始p50/p95/p99、吞吐、所有失败和模型输出。
