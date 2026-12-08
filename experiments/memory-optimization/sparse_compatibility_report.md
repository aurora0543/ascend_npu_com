# W16A16SC兼容性核查

本机硬件（310P3/300I Duo）、MindIE 3.1.0和ATB具备浮点稀疏压缩执行路径。msModelSlim 8.2.1有ADMM float_sparse处理器，以及预编译`compress_excutor`，所以无需重新编译算子。ATB `W16A16SparseCompressedLinear`将压缩weight与index注册为buffer，`LinearTypeV2.W16A16SC`选择对应执行路径；官方说明压缩weight/index用I8编码FP16稀疏值，不能把这种I8容器误称普通INT8数值量化。

可核查的官方支持模型仅Qwen3-32B。安装包Qwen支持矩阵列300I Duo worldSize=4，当前只有2个逻辑NPU。模型发布者README允许按实际TP分片压缩，但没有提供TP2的运行和准确率验证，故“4卡矩阵”是已验证范围，不构成数学上TP2不可能的证明。

已查询真实模型仓库Eco-Tech/Qwen3-32B-w16a16s-310：发布的是稀疏未压缩权重，共16个大分片约66 GB，需要先载入并切分，再调用compressor，才能得到NPU压缩执行权重。该权重本身不等于HBM已节省。其README的测试镜像为MindIE 2.3.0，并给出AIME24/BoolQ/GSM8K结果；这些是发布者数据，绝不当作本机测量。

当前未开展模型级稀疏转换/部署：在TP2支持尚无有效证据、32 GiB主机内存配额下，完整32B稀疏模型校准/切分还会涉及显著下载和加载开销。按本轮“兼容性不足时及时转向”要求，保留官方文档、模型支持矩阵、发布仓库metadata/config/README和本机组件hash，转向已经可验证的多卡卸载与显存感知切分。此项状态为**硬件/组件支持，官方验证模型拓扑与当前双卡不匹配，模型级部署和显存收益未验证**，不是已完成的优化结果。

后续若有受支持TP2压缩checkpoint或明确TP2适配依据，验证须同时具备：未压缩同模型有效对照、两卡实际压缩tensor/index字节、NPU进程显存、真实执行图路径、推理输出，以及稀疏前后同一测试集准确率。单纯置零、减小磁盘文件或只运行压缩器不满足验收。

证据：`results/memory-methods/sparse/`；官方文档：https://github.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/w16a16sc.md；发布模型：https://www.modelscope.cn/models/Eco-Tech/Qwen3-32B-w16a16s-310。
