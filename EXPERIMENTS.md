# 双卡 MindIE 通信实验

工作区按 `experiment1-*` 至 `experiment12-*` 保存了 12 项方法的实验说明。主机有 2 张 Ascend 310P3，安装 MindIE 3.1.0 与 CANN 9.0.1。实验 10 已用 ATB-Models 的 Qwen2.5-7B runner 完成单卡与 TP=2 对比；MindIE Service 本身尚未配置 Qwen2.5 服务端点。

TP=1 的五次生成中位数为 2.085 秒，TP=2 为 1.157 秒。PP 在当前 Qwen ATB 图初始化时因 QKV split 尺寸错误而失败；TP=2、PP=2 需要四张卡；稠密 Qwen2.5 不适用 EP。详情见[实验 10](experiment10-parallel-strategy/README.md)。

实验 5 使用 CANN 自带 HCCL Test 跑通双卡 AllReduce。实验 12 的 `HCCL_BUFFSIZE=120/256` 单轮 A/B 没有显示稳定收益。相关命令、原始输出和限制见对应实验说明与[实验记录](EXPERIMENT_NOTES.md)。

`tools/benchmark_openai.py` 可在 MindIE OpenAI 兼容服务启动后记录流式 TTFT、流间隔代理值、总耗时和 token 数，并保存 CSV。它不直接测量 collective 时延；通信开销结论仍需结合 ATB/HCCL profiler。Qwen2.5-7B checkpoint 现已从 BF16 替换为 FP16，原 BF16 权重已删除；详见[实验记录](EXPERIMENT_NOTES.md)。

实验 1 的本机核查确认 MindIE 3.1.0 的 `ModelConfig.plugin_params={"plugin_type":"prefix_cache"}` 可启用前缀复用，缺省时关闭。最新有效运行 `20261128T110929Z` 中 TTFT 中位数 138.838→97.472 ms（-29.8%），缓存 reporter 确认 9/10 测量请求命中 256 token。msprof rank/device 1 报告中 AllReduce 累计时间 2,780.039→1,973.172 ms（-29.0%），调用次数基本不降；完整分析和采集范围见[实验 1](experiment1-prefix-cache/README.md)。

可从仓库根目录运行 `./experiment1-prefix-cache/run_prefix_cache_ab.sh` 自动复测。脚本会生成按时间戳归档的配置、CSV 和服务日志；需在 MindIE/NPU 依赖已安装的交互容器内运行。

自动复测现默认通过 CANN 9.0.1 `msprof` 采集 HCCL、task-time 与 runtime-api 数据，分别保存 baseline 和 prefix-cache 原始时间线；设置 `PROFILE=0` 可关闭。Profiler 会增加开销，应只在 profiler 两组之间比较通信数据。

实验2、7、8已增加可复跑的双卡 HCCL代理微基准，统一入口为 `tools/run_proxy_experiments.py --only 2,2-int8,7,8`；dry-run可用 `--dry-run`。实验2的 INT8 压缩代理实测每 rank 传输 payload 减少 50%，relative RMSE 0.999%（阈值2%），但该消息大小的 collective 延迟略高；该方法尚需接入 Qwen 并按层校准。其余代理结果不等于 Qwen 模型级优化，详见各实验 README。实验9已完成拓扑/绑核探索；实验4当前无受支持的算法选择器。逐项执行记录见[实验计划与进度](EXPERIMENTS_2_3_4_6_7_8_9_PLAN.md)。

1–12 项的继续/放弃状态及必要前提见[实验去留表](EXPERIMENT_DECISIONS.md)。已用 Qwen TP=2 验证 MindIE 示例中的 `HCCL_ALGO`/`HCCL_OP_EXPANSION_MODE=AIV`、ATB `hccl_buffer`、`ATB_OPERATION_EXECUTE_ASYNC`：这些配置可加载，但当前没有稳定通信收益；Ring/Pipeline 两设置 profiler 均选 Ring。完整参数筛查结果见[Qwen运行时配置筛查](experiment5-small-message-collectives/results/qwen_runtime_knobs_20261128.md)。实验9在当前主机放弃；实验2、3、6、7、8、11图级路线保留为候选，不要求用户额外找源码。

官方共享模型候选核查见[共享模型评估](SHARED_MODELS.md)：Qwen3-30B-A3B 与安装版 ATB 的 Qwen3-MoE 路由兼容，适合作为 EP 通信工作负载；当前执行容器 32 GiB RAM 限额在权重加载中触发 OOM，生成的临时 FP16 副本已删除。
