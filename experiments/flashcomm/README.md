# FlashComm 通信与计算融合

对应 Excel 中的“通信与计算融合”。双卡 TP=2 下对同一条长输入运行两次，分别用 `FLASH_COMM_FORCE=0` 和 `FLASH_COMM_FORCE=1` 控制 FlashComm。脚本通过 `FLASHCOMM_ACTIVE` 记录预填充阶段是否实际启用。

- [单次推理入口](run_qwen_flashcomm.py)
- [历史 rank 1 通信记录](../../appendix/README.md)

单独调用 Python 入口时需显式开启 profiler。

在仓库根目录加载环境并设置 `MODEL_DIR` 后运行：

```bash
bash experiments/flashcomm/run_ab.sh
python3 tools/plot.py flashcomm
```

A/B 入口会开启逐 rank profiler，比较生成结果并核对每个 rank 的实际开关状态。完成后在 `results/flashcomm-<UTC时间码>/` 写入 `COMPLETE`。若开启组未进入 FlashComm 路径，检查 MindIE/ATB 版本和该设备上的生效条件，日志保存在各组的 `run.log`。
