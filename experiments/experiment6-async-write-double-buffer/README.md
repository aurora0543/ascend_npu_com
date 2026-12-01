# 实验 6：异步传输与双缓冲

## 现有结果

历史对照中 AllReduce 为 224 次、AllGather 为 8 次，调用数不变；HCCS 数据量从 4.658 MB 到 4.665 MB。单独双缓冲测试耗时增加约 4.5%，没有观察到可用收益。历史材料没有保留逐次日志、完整环境信息和双缓冲耗时绝对值，因此这些数字只作为已有记录，不能当作可复现的完整基准。

## A/B 测试接口

`run_ab.sh` 依次运行用户提供的基线命令和异步传输/双缓冲变体命令，分别保存日志，并记录端到端墙钟时间和退出码。命令应使用相同模型、请求、设备和预热流程；请在命令中配置目标实现的开关及 profiler 输出。脚本本身不推断通信计数，也不代替设备 profiler。

```bash
export BASELINE_CMD='你的基线启动命令'
export VARIANT_CMD='你的启用异步传输与双缓冲的启动命令'
bash experiments/experiment6-async-write-double-buffer/run_ab.sh
```

结果写入 `results/experiment6-async-write-double-buffer-<UTC时间码>/`，包含 `baseline.log`、`variant.log`、`timing.csv`、`run_metadata.txt` 和成功标记 `COMPLETE`。也可通过 `OUTPUT_DIR` 指定输出目录。若某条命令失败，脚本保留日志和已采集的计时，不写 `COMPLETE`。

该接口提供成对执行和基础计时；通信指标仍需由命令所配置的 profiler 独立导出与分析。现阶段此实验用于复测，不属于主要结果。
