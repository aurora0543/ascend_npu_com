# 补充测试 · 小消息 AllReduce

在具备 CANN hccl_test 源码和 MPICH 开发包的双卡 Ascend Linux 环境，从本目录分别运行下列命令。脚本在临时目录编译测试程序，扫描 1 KiB 至 1 MiB 的 FP32 消息。每组预热 10 次，测量 50 次。

```bash
set -o pipefail
ZERO_COPY=0 bash run_hccl_test.sh | tee baseline.log
ZERO_COPY=1 bash run_hccl_test.sh | tee zero-copy.log
```

通过 MPI_INCLUDE、MPI_LIB 和 MPI_BIN 指定非默认 MPICH 路径。比较同一消息大小下的时间、带宽与正确性列。历史零拷贝组在 DDR 预留阶段失败，未形成有效 A/B。目录中的 txt 为历史日志。
