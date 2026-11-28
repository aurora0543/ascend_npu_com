# Shared model check for MindIE/ATB communication experiments

Shared weights are under `/workspace/shared_assets/models` and are read-only. The repository intentionally does not copy them to Git.

## Best model candidate for communication work

**Qwen3-30B-A3B** is the most relevant shared candidate for MoE/EP experiments. The installed ATB-Models contains a `qwen3_moe` router/config path, and the checkpoint advertises 128 experts with top-8 routing. ATB recognized the checkpoint as `Qwen3MoeConfig` and read those expert settings. The model weights are BF16, so an isolated FP16 copy was generated locally; all 18,867 tensors across 16 shards passed dtype/index validation. The original shared checkpoint was not modified.

An EP=2 run with attention DP=2 and MoE EP=2 reached ATB's 48-layer selected-weight loading. It did not finish: the worker was SIGKILLed during layer loading. The container cgroup memory limit is 32 GiB (`memory.limit_in_bytes=34359738368`), and its `oom_kill` counter increased. NPU HBM remained mostly unused at termination. This is a host RAM/cgroup limit for loading the 30B checkpoint, not an ATB router/model-type rejection. The locally generated FP16 copy was deleted after the test to recover disk space; the shared read-only source remains intact.

The installed ATB runtime selects dynamic EP (`ep_level=2`) by default for the Qwen MoE route, which requires `RANK_TABLE_FILE`; it also requires attention DP movement to be enabled. A local static EP setting (`ep_level=1`) plus `DP_MOVE_UP_ENABLE=1`, attention DP=2, and MoE EP=2 passed parallel-layout validation and entered model weight loading.

## Other candidates

| Shared checkpoint | ATB relevance | Fit for this two-card setup |
|---|---|---|
| Qwen3-0.6B | Installed ATB has a `qwen3` route | Excellent quick compatibility/profile smoke test; dense, so it does not exercise expert all-to-all |
| Qwen2.5-7B | Same dense model family as the project checkpoint | Good repeatable dense TP baseline; project already has FP16 weights and validated MindIE path |
| Qwen3-30B-A3B | Installed ATB has `qwen3_moe`; 128 experts/top-8 | Best EP experiment, blocked by 32 GiB container RAM during loading |
| Qwen3.6-35B-A3B / Qwen3-VL MoE / DeepSeek / GLM / Kimi large checkpoints | Some model families have ATB routers, but support and architecture vary | Larger or multimodal checkpoints add RAM/HBM and compatibility constraints; not a lower-cost substitute for Qwen3-30B-A3B |
| Qwen3.5-2B / Qwen3.5-4B | Config type newer than the current installed MindIE/ATB release may support | Useful only after explicit installed-router compatibility check; dense models do not add EP traffic |

For a useful MoE experiment without changing the hardware, the practical requirement is a 32 GiB-or-larger container RAM increase or an official compact/quantized Qwen3-MoE checkpoint supported by this exact ATB release. No checkpoint is tracked in Git.
