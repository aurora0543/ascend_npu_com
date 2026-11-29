# 双卡 310P3 的 ATB 源码实验

> 以下包含初始设计与构建说明。实际执行结果已于 2026-11-29 更新，状态以[实验补测汇总](EXPERIMENT_FOLLOWUP_20261129.md)为准；尤其是实验 7 的 trace 和实验 9 的设备/NUMA 映射。

目标环境为 MindIE 3.1.0、CANN 9.0.1、Qwen2.5-7B FP16、单机 TP=2。已离线核查 [Ascend/MindIE-LLM 3.1.0 固定提交](https://github.com/Ascend/MindIE-LLM/tree/1c18b4b7b907b07025a79f9868c32a0f98c2a8a4/examples/atb_models)。发布包可能带下游修改，上机先记录 CANN、ATB、torch_npu 的实际版本并确认加载路径。以下源码路径均相对 examples/atb_models。

| 方法 | 3.1.0 源码证据 | 可检验的改动与指标 |
|---|---|---|
| 集合通信合并 | QwenDecoderLayer 继承基础 DecoderLayer。atb_framework/models/base/layer/decoder_layer.cpp 的建图顺序为 attention、残差、MLP、残差。常规 row-parallel 的投影在 operations/fusion/linear/linear_parallel.cpp 创建 AllReduce（operations 位于 atb_framework 下）。 | 同一请求的 attention O 投影结果进入 MLP，不能把这两次归约推迟到层尾一起执行。候选是同一层、同一通信组的两个独立微批到齐后打包，或由现有 batch 路径合批。先用两个等长独立请求比较已有 batch=2 与两次 batch=1，同 token 总量，核对归约次数、大小、吞吐、单请求等待。原生合批已经合掉的调用不再计为自研收益。MC2 与 LCOC 是另一路矩阵乘与归约融合，各有 backend 和设备门槛。 |
| 通信优先调度 | core/base/model.cpp 的 SetNodeStreamId 调用 atb::SetExecuteStreamId。models/base/model/decoder_model.cpp 在 enableDap 路径给两组工作设置 WaitEvent、Record 及 stream 1。两个目录均在 atb_framework 下。 | 先重排两个独立微批的就绪节点，使关键微批归约提前提交；生产者完成后才发，消费者读前等待，每个 rank 的同域 collective 保持同序。与原顺序比较同批请求的提交时间、消费者开始时间及端到端延迟。流编号只证明队列归属；若课题要求硬件优先级，还要查实际运行时建流参数并在竞争负载下验证。 |
| 分块通信 | 公共 attention 的 AddSelfOutLinearParallelNode → LinearParallel → 常规 ROW_PARALLEL → AddAllReduceOp。 | 随附补丁在 TP=2 常规 prefill 注意力输出投影中沿最后一维二等分，各自 AllReduce，再拼回原顺序。仅对无量化、无 LoRA 等指定配置打开。先查建图标记、输出和设备 trace。该版本串行计算完整投影后再分块，逻辑总字节相同；若开展流水化，需继续将独立 token 行的投影切开，使下一块 GEMM 与上一块归约重叠，检查尾块、依赖、workspace 和首次消费时刻。 |
| 应用层局部性 | atb_llm/runner/model_runner.py 调用 utils/cpu_binding.py 的 bind_cpus。历史双卡实验两 rank 都报告 NUMA 2。 | 附带的 rank 启动器可在加载框架前用 Linux CPU affinity 对比本地与远端 CPU。固定两张卡、等量互斥 CPU 核、相同请求，测 host 提交间隙、TTFT、E2E。设备数据仍在同一对卡间传输。若目标是改变 NPU 间物理路径，需要第二种可选设备组合。容器若仅允许一个 NUMA 的 CPU，则该对照缺一组。 |
| 协议与缓冲 | atb_llm/utils/mapping.py 将 hccl_buffer 交给 parallel group；atb_framework/core/base/external_comm_manager.cpp 的 GetHcclSubCommDomain 在 globalComm_ 有效时设置 HcclCommConfig.hcclBufferSize 并调用 HcclCreateSubCommConfig。无 globalComm_ 时走自分配 domain，已存在的 domain 也可能复用。 | 用同一构建、QWEN_TP_CHUNK2=0、固定 HCCL_BUFFSIZE，交错 64/128。先在日志关联请求使用的 TP group 和 TP_SUBCOMM_CONFIG（buffer 及 ret=0），再比较同一阶段同一尺寸的 collective。若该 group 走其他入口，继续跟踪实际 communicator 创建函数。协议变化另需 profiler 或 HCCL 日志给出实际算法、协议或传输路径。 |

## 实验 7 上机命令

在原来能运行双卡 Qwen 的开发容器内，用 Bash 从本项目根目录执行。构建依赖包括兼容的 CANN/ATB 开发头文件和库、PyTorch/torch_npu、编译器、CMake 及上游脚本使用的第三方依赖。以下命令在新目录编译，运行时在 results 下组装实验环境。

```bash
set -e
repo=$PWD
src=$(mktemp -d)
git clone --depth 1 --branch 3.1.0 https://github.com/Ascend/MindIE-LLM.git "$src"
test "$(git -C "$src" rev-parse HEAD)" = 1c18b4b7b907b07025a79f9868c32a0f98c2a8a4
patchfile="$repo/experiment7-chunked-collectives/mindie-3.1.0-attention-chunk2.patch"
git -C "$src" apply --check "$patchfile"
git -C "$src" apply "$patchfile"
source /usr/local/Ascend/cann-9.0.1/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
(cd "$src/examples/atb_models" && CMAKE_BUILD_PARALLEL_LEVEL=2 bash scripts/build.sh master)
export BUILT_ATB_MODELS="$src/examples/atb_models/output/atb_models"
bash "$repo/experiment7-chunked-collectives/run_model_chunk_ab.sh"
```

脚本复用实验 2 的 prompt 和真实 Qwen runner，关闭 FlashComm 和 LCOC，使用同一组重编译库分别运行 QWEN_TP_CHUNK2=0/1。模型可用 MODEL_DIR 指定。两组均应打印 QWEN_TP_ATTENTION，新组两个 rank 均应打印 QWEN_TP_CHUNK2 built，且固定请求的输出文本和生成长度一致。若只出现 eligible 标记，检查实际 LinearParallel 分支；若报 Split/Concat format 或 shape 错误，保留首个失败算子、实际 shape、dtype、format，据此决定是否需要布局转换。单组失败就停止速度比较。

通过后，用已有 msprof 请求采集方式对相同 prefill 区间检查一条原归约对应两条较小归约和拼接，核对消息总量、调用数和耗时。再以固定多提示集比较 token ID 或 logits；无 profiler 条件下交错重复两组测时。脚本的单次时延仅作跑通记录。

## 实验 9 上机命令

先从容器 cpuset、lscpu -e=CPU,NODE 和两 rank 的 PCI/NUMA 日志确认可用核。若本地确为 NUMA 2 且远端 NUMA 0 均可用，下例给每个 rank 各 6 核。替换为本机实际 CPU 编号。在已加载原先 ATB 环境的 Bash 中执行。

```bash
for placements in '48-53/60-65' '0-5/12-17'; do
  torchrun --standalone --nnodes=1 --nproc-per-node=2 \
    experiment9-rank-locality/launch_rank_cpus.py --rank-cpus "$placements" -- \
    python3 experiment10-parallel-strategy/run_repeated.py \
    --model_path "$PWD/models/Qwen2.5-7B-Instruct" --tp 2 --pp 1 \
    --max_batch_size 1 --max_input_length 128 --max_output_length 24 \
    --input_texts 'Explain tensor parallelism briefly.'
done
```

启动器读取每个 worker 的 LOCAL_RANK，核对容器允许的 CPU，设置亲和性并关闭 ATB 自动绑核，然后执行相同 runner。启动日志给出 PID 和实际 CPU mask。运行中可核查工作线程的 Cpus_allowed_list；该对照控制 CPU 放置，内存页归属需另行观测。正式计时交替执行两种顺序。

## 离线验证范围

已对干净的固定提交通过 git apply --check，并核对 ATB 源代码中 Split/Concat 的参数、图注册及 HCCL 调用位置。已用模拟 runner 检查 A/B 成功及单 rank 缺少标记时的失败路径，用模拟 Linux 亲和性接口检查 rank 到核组的传递。本地尚无匹配开发栈或 NPU，编译、设备算子格式支持、输出精度与性能均待上机验证。

## 云端开发顺序和交付条件

开发从仓库根目录开始。开发者运行最小的构建、正确性和路径验证，正式性能测试由项目使用者执行。以 3.1.0 发布标签为基础；若云端包有改版，记录实际构建号及差异，将兼容修改重新导出为本仓库补丁。对外部源码工作树的改动都要能从本仓库重新应用。

1. **建立开发基线**。执行 `python3 tools/check_atb_development.py --upstream "$src"`（补丁应用前）。记录驱动、CANN、ATB、MindIE、torch_npu、可用内存、rank 到设备与 CPU mask。按实验 7 步骤构建。先用开关 0 对照原包，固定 prompt 检查输出；记录进程实际加载的 libatb_speed_models、torch 适配库和依赖路径。原包与重编译基线有差异时先定位 ABI、版本或配置。
2. **实验 7 分块**。运行 run_model_chunk_ab.sh。通过后补一个请求范围标记，将两个 rank 的 prefill、decode 与初始化区分。比较每层投影的形状、归约次数与字节，并增加至少两个长度的 token ID 一致性用例。若 310P3 的 NZ 格式不接受 split/concat，在投影输出处分辨逻辑与物理形状；尝试设备支持的布局转换，计入其开销。串行基线可用后，再试按 token 行把 O 投影分块；依次安排 GEMM_i → ready_i → reduce_i → done_i，启动 GEMM_(i+1)，拼接前等待所有 done。分块数量为 1 时走原图，覆盖单 token、奇数行和尾块。保留串行分块作为独立对照。
3. **实验 2 集合通信合并**。用下方原生合批入口和已有 benchmark_fusion.py 建立两个对照。导出同一层两项候选各自的 producer、首个 consumer、dtype、reduceOp、通信域和字节。只有两项同时就绪、无相互依赖、两 rank 顺序一致时，增加可关闭的 pack → AllReduce → unpack 分支。若普通 Qwen 路径始终只有一个就绪归约，继续检查独立微批/DAP 路径。若现有 batch=2 已经实现等价合并，记录原图证据，避免重复打包。验收看相同输入的输出、调用数 2→1、逻辑字节及 pack/unpack 代价，注明是否接入实际模型。
4. **实验 3 调度**。代码 ready_order.py 定义稳定的就绪项顺序，run_ready_order.py 在同一个 HCCL 域对两项独立归约跑 FIFO 和关键项优先。它输出主机首次读到关键结果的时刻。模型接入点为基础 decoder 的独立微批节点创建处。用稳定的微批 ID、层号和操作类型在两 rank 上构造相同顺序，显式插入 producer 记录、通信流等待、归约完成记录和 consumer 等待；输出 rank、节点、stream、event 和提交序号。保留 FIFO 开关。验收包括输出一致、无死锁，以及请求范围内关键消费者实际开始时间。设备流优先级若有匹配官方接口，再另设开关进行竞争验证。
5. **实验 9 局部性**。复用 launch_rank_cpus.py 和前文命令。添加适合本机 cpuset 的启动示例；交付每个 rank 和工作线程实际掩码、NPU 对应关系。没有远端 CPU 配额时记录 cpuset，保留可运行的启动器及单组冒烟。
6. **实验 12 缓冲区**。加载实验 7 输出目录内 atb_models/set_env.sh，运行下方缓冲入口。当前代码按两 rank 的 domain 名称关联 attention 建图和成功的 HCCL 子通信域创建。若走全局域、缓存复用、LCCL 或另一创建 API，跟踪真实句柄来源及缓冲参数，补充实际分支日志和校验器。配置无法作用到目标域时记录调用链。要研究协议须另提供受支持设置和运行时实际选择证据。配置模板有自己的 MC2/backend 设置，两组均使用同一模板；记录设备实际选中后端。

### 新增开发入口

以下命令在已加载匹配环境、从仓库根目录运行。实验 2 为原生合批对照，实验 3 为独立通信调度参考实现。各自固定输入、开启双卡并检查输出。实验 12 启动新的 worker 进程以重新初始化通信域。

```bash
torchrun --standalone --nproc-per-node=2 experiment2-collective-fusion/run_batch_control.py \
  --model_path "$PWD/models/Qwen2.5-7B-Instruct" --tp 2 --pp 1 \
  --max_batch_size 2 --max_input_length 128 --max_output_length 16
torchrun --standalone --nproc-per-node=2 experiment3-communication-priority/run_ready_order.py
# 将下面路径替换为 run_model_chunk_ab.sh 实际打印的结果目录
source "$CHUNK_RESULT_DIR/atb_models/set_env.sh"
python3 experiment12-hccl-buffer-protocol/run_buffer_ab.py --model "$PWD/models/Qwen2.5-7B-Instruct"
```

云端交付一份 `SERVER_HANDOFF.md`，逐项写清代码路径、默认配置、A/B 命令、能观测的指标、已执行的最小验证、证据目录及具体阻塞。区分原生能力、独立参考实现、已接入模型的改动；时延在正式测试后填写。仓库已有的其他实验保留各自的状态。
