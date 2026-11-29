# 补充测试 · 并行策略基线

在配置了 ATB-Models 的双卡 Linux 容器内，从本目录执行固定提示词的 TP=2 基线。环境和 FP16 模型准备见[项目说明](../README.md)。

```bash
set -o pipefail
../tools/with_ascend_env.sh torchrun --standalone --nproc-per-node=2 run_repeated.py \
    --model_path "$MODEL_DIR" --tp 2 --pp 1 --max_batch_size 1 \
    --max_input_length 128 --max_output_length 16 --input_texts 'Explain tensor parallelism.' \
    2>&1 | tee tp-baseline.log
```

查看日志中的 rank 配置及逐次生成记录。历史 PP、EP 与层切分受初始化、设备数量和显存条件限制，目前交付的可运行对照为 TP 基线。若只有 BF16 checkpoint，prepare_fp16.py 可将仓库 models/Qwen2.5-7B-Instruct 转换为本目录下的新 model-fp16 副本；需要 safetensors、torch、足够磁盘空间，源目录与目标目录需支持硬链接。
