# 实验 4 · 分块归约图

使用同一组模型库和相同请求，分别设置 QWEN_TP_CHUNK2=0 和 1。补丁在符合条件的注意力输出投影上构建 split/reduce/reduce/concat 图，脚本核对两个 rank 的建图日志、输出 token ID 和请求窗口内的 HCCL trace。

## 构建与运行

在双卡 Linux 开发容器内，从本实验目录执行。准备与 MindIE 3.1.0 匹配的 CANN/ATB 开发头文件和库、已安装的 ATB-Models、PyTorch/torch_npu、Git、CMake、C++ 编译器和上游构建依赖。首次构建需要访问 MindIE-LLM 仓库，或通过 MINDIE_SOURCE 指向包含指定提交的本地 Git 仓库。

请先按根 README 准备环境和 Python 依赖。[运行环境](../README.md#运行环境)

```bash
export MODEL_DIR=/absolute/path/to/Qwen2.5-7B-Instruct
bash build.sh
# 将下面的路径替换为构建结束时打印的 export 值
export BUILT_ATB_MODELS=/absolute/build/path/examples/atb_models/output/atb_models
bash run_model_chunk_ab.sh
```

启用 profiler 的单次运行结束后，本轮 `analysis/experiment4-comparison.csv` 提供优化前后对照。同目录还有逐配置 CSV、逐样本 CSV 和 PNG。成功后写入 `analysis/COMPLETE`。

build.sh 在 results 下新建源码目录，检出固定提交 1c18b4b 并应用随附补丁。构建结果也记录在该目录的 build.env，可用 source 加载。已有相同补丁及版本的构建产物时，直接从设置 BUILT_ATB_MODELS 开始。

运行脚本在新目录组合本机 Python 包与重编译库，在两组均关闭 FlashComm 以进入补丁适用的常规 TP 路径，预热后采集一次长预填充及 16 个输出 token。两组日志为 mode-0.log、mode-1.log，各组的 trace_metrics.csv 按 rank 给出次数、事件累计时间和逻辑载荷。mode 1 须在两个 rank 打印分块图标记，且两组生成 ID 完全一致。若缺少标记，优先核对补丁版本和实际加载库。

历史 rank 0 两组均为 985 次、662,229,504 B；累计时间由 922.215 增至 1,130.221 ms（+22.56%），16-token 请求 TTFT 由 459.036 增至 574.035 ms（+25.05%）。两组输出 token ID 一致。这次单轮实测未观察到收益。[历史 trace 摘要](results/recorded_trace_summary.txt) · [生成校验](results/recorded_generation_summary.txt) · [测量记录与限制](measurement.md)

成功轮次保存到仓库根目录的 `results/`，并写入 `COMPLETE`。
