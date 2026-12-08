# 受限显存确认实验运行说明

本次目标是单卡实际剩余24 GiB时能否部署14B。FP16与W8A8使用相同输入上限、输出上限和显式KV预算；物理预留、KV预算和最终服务评估分开处理。

- `service_trial.py`：保留独立NPU tensor，使可用HBM接近24 GiB；记录ACL/PyTorch返回的byte和每3秒的npu-smi。服务运行中持续检查预留进程；退出时清理本轮进程组。
- `workload.py`：并发流式请求，保存prompt、服务端token usage、原文、首token、流式事件时间和完整请求结束时延；测试阶段不应用任何SLO门槛。输出token来自server usage，缺失时明确标记为重新tokenize估计。流式事件不保证一事件一token，因此事件间隔不冒充精确ITL。
- `transformers_offload.py`：使用现成Accelerate device map/CPU offload；属于独立Transformers后端，不能与ATB性能混算。输出device map、逐token ID、生成内容和设备内存峰值。
- `patch_c8_order.py`：仅调整本机ATB Python层注册KV参数和删除attention模块的先后顺序。保存原文、diff、hash，并提供hash校验恢复；不编译算子。修复Python异常不等于设备算子支持C8。
- `evaluate_performance.py`：在采集之后，按项目约定的5秒/250ms评估联合达成率和goodput；主结果仍保留原始数值。
- `evaluate_quality.py`：对校准集之外的GSM8K固定先导样本比较FP16/W8A8；失败或达到输出上限而未完成的样本记错。报告Wilson区间及配对差异，不把16题结果当成完整精度证明。

服务示例（仓库根目录执行）：

```bash
bash experiments/memory-optimization/trial_env.sh \
  --model models/DeepSeek-R1-Distill-Qwen-14B-W8A8 \
  --result results/memory-verified/single-confirmation \
  --available-gib 24 --kv-gib 1 --batch 8 \
  --input-cap 384 --seq-cap 768 --output-tokens 256 \
  --client-args --requests 200 --min-seconds 300 --rounds 5 \
  --concurrency 8 --input-tokens 256 --output-tokens 64
```

`--available-gib 0`仅用于不限制容量的FP16质量参考组，不得将该组称为24 GiB部署成功。启动/加载失败使用独立result目录归档，绝不覆盖为成功组。性能小批次冒烟与5轮稳态确认分开报告。
