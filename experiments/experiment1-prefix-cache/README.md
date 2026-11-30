# 实验 1 · 前缀缓存

在同一个端口先后启动两次 MindIE Service，只切换前缀缓存配置。每组先进行就绪探测和预热，再发送 10 条共享前缀请求。使用空闲的双卡 310P3 开发容器，预先加载 CANN，使 msprof 在 PATH 中可用；需要完整的 MindIE Service、MindIE LLM、FP16 safetensors 分片和索引。

## 运行与核验

从本实验目录执行，下列模型目录替换为本机绝对路径。

```bash
export MODEL_DIR="$PWD/../../models/Qwen2.5-7B-Instruct"
source ../../tools/setup_env.sh
bash run_prefix_cache_ab.sh
```

默认端口为 1025，可用 PORT 改动。PROFILE=0 仅采集请求性能。服务启动失败时查看终端末尾及结果目录的服务日志。等待真实推理就绪的默认上限为 600 秒，可通过 STARTUP_TIMEOUT 调整。

脚本打印本轮结果目录的绝对路径。两份请求 CSV 分别记录 TTFT、TPOT 代理值和请求时延。查看 prefix_cache_service.log 中的 Prefix Cache Reporter，核对实际命中数。对启用采集的运行，在仓库根目录依次执行导出和提取：

```bash
cd ../..
bash tools/export_experiment1.sh results/实验1结果目录名
python3 tools/plot.py experiment1
```

将 `results/实验1结果目录名` 替换为采集脚本打印路径相对于仓库根目录的路径。导出脚本处理 baseline 和 prefix_cache 下的所有 `PROF_*` 目录。若需单独检查设备 1 的 HCCL 统计，可在本实验目录执行：

```bash
run=../../results/实验1结果目录名
for arm in baseline prefix_cache; do
    python3 ../../tools/summarize_hccl.py "$run/${arm}_msprof" \
        --device device_1 --label "$arm" --output "$run/${arm}_hccl.csv"
done
```

total_time_ns 除以一百万换算为 ms。历史窗口含启动和预热，缓存命中 9/10，设备 1 累计通信时间下降 20.4%。[历史记录](history/20261128T110929Z/analysis.md)

原始结果、提取命令及绘图输出位置见[根目录运行说明](../../README.md)。
