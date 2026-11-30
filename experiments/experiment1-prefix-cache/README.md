# 实验 1 · 前缀缓存

在同一端口运行 baseline 与 prefix cache 服务配置，比较 10 条有共享前缀的请求。默认完成 1 轮 ABBA 对照，每次服务启动后先做真实就绪探测和预热。使用双卡 310P3、完整 MindIE Service/MindIE LLM、FP16 safetensors 模型，并预先加载 CANN 使 `msprof` 可用。

## 运行与分析

从本实验目录执行：

```bash
export MODEL_DIR="${MODEL_DIR:-$PWD/../../models/Qwen2.5-7B-Instruct}"
source ../../tools/setup_env.sh
bash run_prefix_cache_ab.sh
cd ../..
run="results/实验1结果目录名"
bash tools/export_experiment1.sh "$run"
python3 tools/plot.py experiment1 --run "$run"
```

`PREFIX_CACHE_ROUNDS` 可增加 ABBA 重复次数；默认单轮结果用于链路验收，不能支持稳定性结论；`PROFILE=0` 只保留请求性能，不会产生通信图表。将 `results/实验1结果目录名` 换成脚本实际打印的本轮结果目录。导出脚本逐组检查并导出 device 1 的 HCCL 数据库。

每轮保存独立服务日志、请求 CSV 和 profiler。`plot.py` 输出 HCCL 调用数、事件累计时长、成对变化与样本范围。HCCL 窗口包含启动、就绪探测、预热和请求；事件可能重叠，累计时长不是请求墙钟延迟。请求 CSV 中的 TTFT/TPOT 与通信事件时间分开解释。

实验 1 的本轮原始结果在 `results/experiment1-prefix-cache-<UTC时间码>/`，机器生成的汇总表在 `resource/latest/experiment1-prefix-cache.csv`。各实验共同的运行边界见[根 README](../../README.md)。
