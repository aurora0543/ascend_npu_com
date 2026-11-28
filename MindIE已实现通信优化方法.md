| 分类 | 方法 | 本机 310P 支持与验证状态 | 初步实现路径 | 备注 |
|---|---|---|---|---|
| 减少通信需求 | 前缀缓存（Prefix Cache） | MindIE 声明支持；尚未核实当前 Qwen 配置入口 | 查本机 MindIE/ATB 版本文档和配置样例，再做缓存命中 A/B | 用命中计数和 profiler 验证 |
| 通信算法改进 | 集合通信操作融合 | 需确认 Qwen TP 图中是否存在可融合操作 | 改 ATB-Models 图或添加自定义 ATB 操作 | 先检查真实调用与依赖 |
| 通信算法改进 | 通信任务优先级调度 | 待时间线分析 | 修改模型侧任务、流和事件依赖 | HCCL 私有队列不可假定可调 |
| 通信算法改进 | 集合通信算法（Ring / Tree） | CANN 自带 HCCL Test 可用；未确认受支持的算法选择器 | 查官方接口，否则用独立微基准代理比较 | 双卡算法差异需实测 |
| 通信算法改进 | 小消息低延迟通信 | 双卡 AllReduce 基线已跑通 | 先用 CANN HCCL Test 测本机 payload，再定位 Qwen 中真实通信 | 1 KiB–1 MiB 测得约 101–110 微秒；zero-copy 预留内存失败 |
| 通信算法改进 | 异步传输与双缓冲 | 待模型依赖与时间线分析 | 在 ATB/模型代码中管理异步传输、双缓冲及 event | 必须验证缓冲区生命周期 |
| 通信算法改进 | 分块通信 | 待确认安全切分点 | 修改 ATB 模型图并扫描块大小 | 需同时考虑额外启动开销 |
| 通信算法改进 | 通信与计算融合 | 待定位可独立计算区间 | 重排 ATB 图并用 stream/event 建立重叠 | 以 profiler 暴露等待为准 |
| 资源调度优化 | 通信局部性放置 | 有两张 310P3；拓扑和亲和性尚未检查 | 检查 NPU/CPU/NUMA 拓扑并对比受支持绑定 | 单机结论不能外推多机 |
| 资源调度优化 | 并行策略组合（TP / PP / EP） | TP=2 实测可用；PP=2 的 Qwen 图初始化失败；EP 不适用于稠密 Qwen2.5 | 用 ATB-Models 参数比较受支持布局 | TP=1 中位数 2.085 秒，TP=2 为 1.157 秒；TP=2×PP=2 需四卡 |
| 资源调度优化 | 分层与切分点调节 | 当前 Qwen PP 图不能启动 | 需修改层分配、权重加载和阶段通信 | 暂无 PP 基线 |
| 通信链路改进 | 协议与缓冲优化 | HCCL_BUFFSIZE 可做微基准 A/B；单轮未见稳定收益 | 比较有文档依据的 HCCL/ATB 设置，并复测中位数 | 120 与 256 MB 的 4–64 MiB 延迟差异不超过约 0.4% |

## 本机软件环境

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/mindie/latest/mindie-llm/set_env.sh
source /usr/local/Ascend/mindie/latest/mindie-service/set_env.sh
```

本机 CANN 版本为 9.0.1，MindIE 为 3.1.0。Qwen2.5-7B 权重位于 `models/Qwen2.5-7B-Instruct`，原始权重为 BF16；310P3 直接加载 BF16 会失败，实验 10 用单独生成的 FP16 派生副本进行模型推理测试。

## MindIE 服务

安装目录的服务配置是四卡 Llama 示例，不能直接当作本项目 Qwen 双卡配置。当前完成的 TP 对比使用 ATB-Models 本地 runner，MindIE Service 端点尚未运行。
