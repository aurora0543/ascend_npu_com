# Atlas 300I Duo 通信资源控制核查

## 补充：通信路径切换实测

随后测试默认路径、`HCCL_INTRA_PCIE_ENABLE=1,HCCL_INTRA_ROCE_ENABLE=0`、`HCCL_INTRA_PCIE_ENABLE=0,HCCL_INTRA_ROCE_ENABLE=1`、`HCCL_INTER_HCCS_DISABLE=true`。双 rank，16/32/64 MiB，100 次迭代、10 次预热；四组均通过正确性校验。

| 配置 | 64 MiB 算法带宽 GB/s | HCCS TX 增量 GB | eth0 TX 增量 |
|---|---:|---:|---:|
| 默认 | 12.59631 | 17.82 | 11854 B |
| PCIe=1、RoCE=0 | 12.59415 | 17.80 | 324 B |
| PCIe=0、RoCE=1 | 12.57284 | 17.82 | 320 B |
| INTER_HCCS_DISABLE=true | 12.56967 | 17.82 | 278 B |

这些配置没有使该芯片对改走容器 eth0；HCCS 计数仍显著增长，配对日志均为 `linkTypeRaw[0]`。不能仅按开关名称声称已切换为 PCIe 或 RoCE。容器 eth0 为 IPvlan；可见 hns_0–hns_3 sysfs 设备、hns_0 ACTIVE，但无 `/dev/infiniband` 映射，未证明存在可用的模型数据 RoCE 路径。`HCCL_SOCKET_IFNAME` 选择主机建链接口，不能据此把 collective 数据转成 TCP。

证据见 `transport_results.json`、`transport-*.log` 和 `transport-diagnostics-*.log`；`test_paths.py` 是顺序执行的小型测试工具，需先加载 CANN/MPI 动态库环境。初次验证错误使用 30 秒连接超时，HCCL 要求至少 120 秒；已修正并重新获得上述有效结果。早期 `path-*.log` 属于探索/不完整构建，不能用于路径判断。

核查时间：2026-12-09 23:39–23:52（UTC+8）。CANN 9.0.1，驱动 25.5.0，固件 7.7.0.6.236；物理 NPU 32 的两颗 310P3，逻辑设备 0/1。没有运行后台竞争负载，没有启动 MindIE，也没有修改板级设置、虚拟设备或计算资源分组。

## 逐项发现

| 方向 | 证据与结果 | 能否作为本次带宽限制 |
|---|---|---|
| HCCS lane/速率 | 驱动 DSMI HCCS 子命令列出状态、lane、统计及 credit 查询，没有发现 lane/速率设置命令。`dms_hccs.mk` 的 310P 分支仅启用按 channel 统计；lane 详情宏在 910B 分支启用。只读 DSMI lane 查询返回 65534，即 `DRV_ERROR_NOT_SUPPORT`。`npu-smi set -h` 返回容器中不可执行。 | 当前接口和运行环境下未找到可用机制；不能推断宿主机/厂商固件绝无其他接口。 |
| SDMA channel 数量 | HCCL/HCOMM 已安装头文件、库环境变量字符串中未找到 SDMA channel 数量上限开关。`dsmi_capability_group_info.sdma_number` 确实存在，`dsmi_create_capability_group` 标注支持 310P，但这是设备 TS 资源分组，不是 HCCL 环境参数。group 0 的只读查询成功但返回 `state=0`，不能据此获取当前有效 SDMA 总数或证实可按进程限流。 | 尚无经验证的限制机制。没有创建资源分组或修改设备分配；需先确认资源组与 MindIE 进程绑定及恢复方法。 |
| 并行 stream 数量 | `HcclThreadAcquire(threadNum)`、`HcclChannelAcquire(channelNum)` 是自定义通信资源申请接口，不是自动约束现有 AllReduce 的上限。`aclrtSetStreamResLimit` 的枚举仅含 Cube/Vector core。算法自行计算 stream 数；未找到用户可配置的 HCCL 全局 stream 上限。 | 未找到可直接应用于 MindIE 的 stream 限制参数。 |
| HCCS QoS | `HcclCommConfig.hcclQos` 和 `HcommChannelDesc.hccsAttr.qos` 确实存在，不能笼统称为“无 HCCS 控制”。本次测试通信域 QoS=0/7，日志确认 `SetHcclQos` 接受配置。 | 本次无竞争条件下未观察到带宽限制，详见下表。仅能排除这两个配置形成所需档位，不能说明所有 QoS 策略无效。 |
| 隐藏/内部参数线索 | 对 libhccl、libhccl_alg、libhccl_plf、libhccl_fwk、libhcomm 与 runtime 的字符串进行了清单化检查。发现算法、buffer、RDMA QP、路径开关、QoS 线索，未找到 SDMA channel/stream 限制或按 GB/s 的速率参数。 | 字符串扫描不是完整源码审计，不能证明不存在未公开接口；本次没有足够证据启用未知控制。 |

`HCCL_RDMA_QPS_PER_CONNECTION` 及 RDMA TC/SL 控制以太网 RDMA，不能当作板内 HCCS 限速。`HCCL_INTER_HCCS_DISABLE` 是路径开关，不是 lane 数或速率档位。`HCCL_BUFFSIZE` 是缓存大小，不能把缓存 MB 当成链路 GB/s。

## HCCL Test 实测

使用 CANN 自带 AllReduce test，将无配置的通信域初始化替换为 `HcclCommInitRootInfoConfig`，仅设置通信域 `hcclQos`。修改见 `hccl_test_qos.patch`；可用 `bash test_qos.sh` 复现。两个 rank、FP32 sum、16/32/64 MiB、100 次迭代、10 次预热、HCCL buffer 120 MiB；默认、QoS=0、QoS=7 各三轮，27 个结果全部正确性校验通过。无后台竞争，不同时运行其他 NPU 工作负载；启用相同 INFO 日志以确认参数。

| 通信域配置 | 64 MiB 算法带宽中位数 GB/s | 三轮范围 GB/s |
|---|---:|---:|
| 默认 | 12.58160 | 12.57463–12.58621 |
| QoS=0 | 12.57603 | 12.56226–12.59224 |
| QoS=7 | 12.58812 | 12.58094–12.59458 |

QoS 配置没有形成 10、5、2.5、1、0.5、0.1 GB/s 档位。这里的 GB/s 是 AllReduce 算法有效带宽，不是物理链路标称上限。

另测 `HCCL_ALGO=AllReduce=level0:ring`：在 `HcclGetRootInfo` 阶段失败，未输出带宽；保留为失败记录，不能推断 ring 算法性能或 stream 限制效果。原厂测试程序对该失败仍可能返回退出码 0，因此以有效结果行和正确性校验为准。

## 后续入口

本轮未找到已验证可用的真实限速机制，按要求暂不进入 MindIE 带宽分档测试。最有价值的剩余线索是厂商确认 310P 的 TS capability group 能否仅限制通信 SDMA、能否绑定服务进程，以及板内 HCCS QoS 是否需要宿主机侧仲裁配置。当前 QoS 全局只读查询返回 `DRV_ERROR_NOT_SUPPORT`，不能直接套用通用 MPAM/DDR QoS 结构去写寄存器。

证据：`platform.txt`、`query_resources.c/.txt`、`library_scan.json`、`configuration_diagnostics.log`、`qos-*.log`、`results.json`，以及两次算法测试原始构建/运行日志 `algorithm-*.log`。本轮只读查询程序按安装的 driver 头文件编译，避免与 toolkit 中新版本 DSMI 结构混用。
