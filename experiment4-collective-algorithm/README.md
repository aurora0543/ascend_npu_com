# 实验 4：集合通信算法选择（Ring / Tree）

## 目标

在相同 collective、消息大小和设备拓扑下比较 Ring、Tree 等算法。双 rank 拓扑可能没有明显算法差别，是否有收益需要实测。

## 初步实现方案

先查本机 HCCL 文档是否公开提供算法选择接口或配置。若没有受支持的选择方式，不要修改 HCCL 私有二进制；可先用独立双 rank 微基准实现不同算法作为代理对照，但必须说明它不等同于生产 HCCL 路径。

## 首轮实验

固定设备绑定，对多个消息大小执行同步双 rank 测试，记录中位数、P95、校验结果。保持算法以外的环境与参数不变。

## 本机可行性与当前状态

MindIE 3.1.0 随包环境示例包含 `HCCL_ALGO="level0:NA;level1:pipeline"`，因此存在公开的 HCCL 算法选择配置入口。我们在双卡 310P3 用 `HCCL_ALGO=level0:NA;level1:ring` 和 `...pipeline` 做同一 2 MiB AllReduce，并从 msprof `HCCLOpSingleDevice.alg_type` 核验实际算法。两种设置均报告 `RING-RING-RING`，没有证据显示此双卡拓扑/操作切换到 pipeline；中位数也在噪声范围内（约0.73–0.75 ms）。故目前不能宣称完成 Ring/Pipeline 对照，但也不再标作“完全没有选择器”：配置入口已找到，实际可选算法仍受拓扑与 HCCL 操作限制。

**2026-11-28 结论：**`HCCL_ALGO` 是公开入口，但当前 2-rank 310P3 AllReduce 下两种配置都选中 Ring。实验4的下一步不是找源码，而是针对 HCCL 文档列出的合法 level/op 写法和本机拓扑做小型 selector 探测；只接受 profiler 中算法标签真实变化的对照。若当前双卡拓扑始终只选择 Ring，则此算法项对该设备/collective 结项。

## 判定标准

必须确认测试确实切换了算法，并通过正确性检查。仅观察不同消息大小的延迟曲线不能证明算法选择带来收益。
