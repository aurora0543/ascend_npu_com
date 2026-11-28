# 实验 5：小消息集合通信时延

## 目标

测量 TP 常见小消息在本机 HCCL 上的固定操作时延，并寻找可验证的降低固定通信开销的方法。

## 初步实现与测试

使用华为 CANN 9.0.1 随附的 `tools/hccl_test` 做双 rank fp32 AllReduce。官方测试源码位置：`/usr/local/Ascend/cann-9.0.1/tools/hccl_test`。MPI 头文件位于 `/usr/include/mpich-aarch64`，库位于 `/usr/lib64/mpich/lib`。为保持项目整洁，源码副本和编译产物已移除，原始结果仍保存在本目录。

小消息基线命令参数为 `-b 1K -e 1M -f 2 -d fp32 -o sum -p 2 -n 50 -w 10 -c 1 -z 0`，通过 MPICH 启动两个 rank，并设置 `HCCL_TEST_USE_DEVS=0,1`、`HCCL_BUFFSIZE=120`。基线中 1 KiB 至 1 MiB 的所有尺寸都通过正确性校验，平均时延约为 101–110 微秒。详见 [`hccl_allreduce_baseline.txt`](hccl_allreduce_baseline.txt)。

## 额外可行性探测

HCCL Test 的 `-z 1` zero-copy 模式在本机申请 4 MiB DDR 区域时失败，工具报告可用量为 0、总量为 20 MiB，未进入集合通信。详见 [`hccl_allreduce_zero_copy.txt`](hccl_allreduce_zero_copy.txt)。这不是性能结果，而是当前运行环境无法执行该模式。

## 判定标准与当前结论

CANN HCCL Test 已证明双卡通信基线可运行，但这只测量独立集合通信，不代表 Qwen 服务中的真实 TP 通信。若要声称优化有效，需结合模型 HCCL/ATB profiler 跟踪。

## 已安装运行时配置筛查（2026-11-28）

从 MindIE/ATB-Models 随包环境样例筛出 `HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_ALGO=...pipeline`、`ATB_OPERATION_EXECUTE_ASYNC=1`，并结合 ATB `hccl_buffer` 配置做 Qwen TP=2 测试。当前 AIV 的调用数/字节与默认相同、wait 数据波动；pipeline selector 在设备 profile 里仍选中 RING；ATB async 无时延改善；buffer设置的差异小且受顺序漂移影响。完整测量和原始日志见[`qwen_runtime_knobs_20261128.md`](results/qwen_runtime_knobs_20261128.md)。这些是可用入口，但本轮没有找到稳定的 Qwen 通信收益，保持默认配置。
