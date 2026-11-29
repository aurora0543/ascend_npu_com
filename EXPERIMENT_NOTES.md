# 实验记录与主机信息

最后更新：2026-11-28

> 本文件仅保存 2026-11-28 的环境与历史基线。当前 1–12 状态以[实验总览](EXPERIMENTS.md)为准；停止的实验见[红色实验说明](RED_EXPERIMENTS.md)。

## 主机与软件

- 设备：2 × Ascend 310P3，设备 ID 0、1。
- 软件：MindIE 3.1.0、CANN 9.0.1，MPICH 位于 `/usr/lib64/mpich`。
- 模型：`models/Qwen2.5-7B-Instruct`，现已替换为 FP16 分片（339 个张量均为 FP16）；原 BF16 checkpoint 已按用户要求删除。
- MindIE Service 尚未配置 Qwen2.5 TP=2 服务；实验 10 使用 ATB-Models 的本地推理 runner。

## 首轮选择与测试

1. 实验 5：用华为 CANN `hccl_test` 测小消息双卡 AllReduce 基线。1 KiB–1 MiB 均通过校验，平均时延约 101–110 微秒。zero-copy 探测因 4 MiB DDR 预留失败（可用内存 0、总量 20 MiB），没有执行通信。
2. 实验 12：比较 `HCCL_BUFFSIZE=120` 与 `256`，双卡 fp32 AllReduce，1–64 MiB，20 次迭代、5 次预热，正确性均通过。4–64 MiB 差异不超过约 0.4%；1–2 MiB 波动较大。每个设置仅测一轮，结论不充分。
3. 实验 10：用固定提示词与 24-token 输出比较单卡 TP=1 和双卡 TP=2，重复五次。TP=2 中位数约 1.157 秒，TP=1 中位数约 2.085 秒。PP=2 的 Qwen 图初始化失败；TP=2 × PP=2 需四张卡，EP 不适用于稠密 Qwen2.5。

4. 实验 1：MindIE 3.1.0 的模型 `plugin_params={"plugin_type":"prefix_cache"}` 启用前缀复用，默认关闭。最新有效 msprof A/B（`20261128T110929Z`）的 TTFT 中位数降低 29.8%，reporter 确认 9/10 测量请求命中 256 token。rank/device 1 的 HCCL 报告中 AllReduce 累计事件时间降低 29.0%，调用数略增；其他 collective 中 AllGather 时间上升。累计事件时长不等于 wall-clock 关键路径，且 profile 覆盖初始化/预热/就绪探测/请求。本轮结果及限制见实验 1 README。

原始 HCCL 输出保存在实验 5 目录，模型并行 runner 输出和 PP 调试跟踪保存在实验 10 目录。为清理工作区，曾移除重复的 vendor 测试源码/二进制副本与重复失败日志。2026-11-28 按用户要求将 BF16 checkpoint 转为 FP16 后替换原模型目录，BF16 源目录已删除；旧的 `prepare_fp16.py` 仅记录转换过程，不适用于当前 FP16 模型目录。

## HCCL 测试复现

CANN 自带测试源码在 `/usr/local/Ascend/cann-9.0.1/tools/hccl_test`。以下命令展示临时复制、编译和消息扫描方式；测试源码无需长期保存在仓库：

```bash
TEST_DIR=$(mktemp -d)/hccl_test
cp -a /usr/local/Ascend/cann-9.0.1/tools/hccl_test "$TEST_DIR"
mkdir -p "$TEST_DIR/local_mpi"
ln -s /usr/include/mpich-aarch64 "$TEST_DIR/local_mpi/include"
ln -s /usr/lib64/mpich/lib "$TEST_DIR/local_mpi/lib"
source /usr/local/Ascend/cann-9.0.1/set_env.sh
make -C "$TEST_DIR" MPI_HOME="$TEST_DIR/local_mpi" ASCEND_DIR=/usr/local/Ascend/cann-9.0.1
export PATH=/usr/lib64/mpich/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.1/lib64:/usr/lib64/mpich/lib:$LD_LIBRARY_PATH
export HCCL_TEST_USE_DEVS=0,1
export HCCL_BUFFSIZE=120
mpirun -n 2 "$TEST_DIR/bin/all_reduce_test" -b 1K -e 1M -f 2 -d fp32 -o sum -p 2 -n 50 -w 10 -c 1 -z 0
```

## 并行策略复现

模型目录现为 FP16，可直接用于 310P3。历史上 BF16 转 FP16 的准备脚本 `experiment10-parallel-strategy/prepare_fp16.py` 不再适用于当前模型目录，不要再次运行。

```bash
source /usr/local/Ascend/cann-9.0.1/set_env.sh
source /usr/local/Ascend/atb-models/set_env.sh
```

然后按实验 10 README 中的命令分别启动 TP=1 和 TP=2。PP 需要设置 `USE_PP_OVERLAY=1`、`MASTER_IP=127.0.0.1` 和空闲端口；本机已知该配置会在 QKV split 图初始化时失败。
