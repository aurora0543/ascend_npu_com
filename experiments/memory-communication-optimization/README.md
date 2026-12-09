# 显存与通信协同优化（独立阶段）

本目录只保存本阶段的新矩阵、数据和报告，不修改 `experiments/memory-optimization/` 下已有报告/结果。

- `run_matrix.sh`：固定 W8A8 TP2、每卡约24GiB启动前可用显存、KV池4GiB、16并发、256输入/64输出token；跑基础batch8、batch16、prefix cache+batch8、prefix cache+batch16，每格3个独立服务实例，每实例3轮、每轮至少180秒。
- `generate_workload.py`：16条共享前缀/不同请求尾部的固定负载，tokenizer chat-template核验为256 token。
- 原始状态和各轮数据见 `history/20261208-w8a8-ab/`。
- 执行：`nohup bash experiments/memory-communication-optimization/run_matrix.sh > experiments/memory-communication-optimization/history/20261208-w8a8-ab/launcher.log 2>&1 < /dev/null &`。

高层实验方案、方法适用边界和正式报告见本目录的《大模型端侧推理显存与通信协同优化测试报告.md》。
