# AIS-Bench 50 并发实验报告

状态：已完成执行，逐轮数据已归档。测量记录更新时间：2026-12-07T18:55:33+00:00（测试机 UTC 时钟）。
已执行 31/31 轮；有效 31 轮。

| 测试口径 | 设置 |
|---|---|
| 模型/设备 | Qwen2.5-7B-Instruct FP16；2 个 Ascend 310P3 芯片（板卡 0、chip 0/1）；MindIE 3.1.0 |
| 请求 | AIS-Bench 流式接口；客户端并发 50；每轮 50 请求；相同共享前缀输入；输出上限 128 token |
| TTFT / TPOT | 首 token 时延 / 请求平均每输出 token 时延，单位 ms；展示均值和 p95 |
| 联合达成率 | 所有提交请求中 TTFT ≤ 2000 ms 且 TPOT ≤ 100 ms 的比例；失败和无效请求不计达标 |
| 有效轮次 | 50/50 成功、实测最大并发 50、每条输出 128 token、OOM 无新增 |
| 资源前提 | 每轮清理所属进程已退出的 MindIE IPC；检查共享内存及 OOM 增量 |
| 采集范围 | 不启用通信 profiler；原始 AIS-Bench 记录、配置和失败日志逐轮归档 |

## 单项方法

| 编号 | 本轮实际配置/方法 |
|---|---|
| 1 | 前缀缓存：plugin_type=prefix_cache |
| 2 | 服务合批：maxBatchSize=50 |
| 3 | 异步流水线：MINDIE_ASYNC_SCHEDULING_ENABLE=1（替代旧 DAP） |
| 4 | 预填充预算：batch=2、tokens=2048（替代旧分块 collective） |
| 5 | 双单卡副本：2 实例、worldSize=1（替代旧局部 MLP 复制） |
| 6 | ATB 双 stream：ATB_USE_TILING_COPY_STREAM=1（不等同于通信双缓冲） |

实验 3–6 按可运行服务能力调整方法，与旧实验实现的区别见[运行说明](experiments/ais-bench-50-config-ab/README.md)。

## 正向组合及复测

同一配置全部有效轮次一起汇总；p95 列为各轮 p95 的中位数，达成率列给出各轮范围，不挑最好一轮。
候选包括：联合达成率提高；或 TTFT/TPOT 至少一项改善 5% 且另一项回退不超过 5%。时延改善但未联合达标会单独标明。

| 配置 | 有效轮数/执行轮数 | TTFT p95 ms | TPOT p95 ms | 联合达成率范围 | TTFT 变化 | TPOT 变化 | 结果类型 |
|---|---:|---:|---:|---:|---:|---:|---|
| 基线 | 3/3 | 2344.61 | 342.93 | 0%–0% | — | — | 参考 |
| 1+2 | 3/3 | 1042.56 | 79.12 | 100%–100% | -55.5% | -76.9% | 全部请求联合达标 |
| 1+2+3 | 1/1 | 1041.64 | 75.65 | 100%–100% | -55.6% | -77.9% | 全部请求联合达标 |
| 1+2+6 | 1/1 | 1040.13 | 79.12 | 100%–100% | -55.6% | -76.9% | 全部请求联合达标 |
| 2+6 | 2/2 | 2319.97 | 90.04 | 80%–80% | -1.1% | -73.7% | 联合达成率提高 |
| 2+3 | 2/2 | 2335.83 | 86.79 | 74%–80% | -0.4% | -74.7% | 联合达成率提高 |
| 2+4 | 1/1 | 2751.32 | 93.92 | 68%–68% | +17.3% | -72.6% | 联合达成率提高，存在时延回退 |
| 1+3 | 1/1 | 1029.36 | 318.94 | 0%–0% | -56.1% | -7.0% | 时延改善，未全部联合达标 |
| 3+6 | 1/1 | 2304.23 | 320.97 | 0%–0% | -1.7% | -6.4% | 时延改善，未全部联合达标 |
| 1+6 | 1/1 | 1041.68 | 339.10 | 0%–0% | -55.6% | -1.1% | 时延改善，未全部联合达标 |
| 1+4 | 1/1 | 1822.11 | 340.66 | 0%–0% | -22.3% | -0.7% | 时延改善，未全部联合达标 |

本负载下优先复现 **1+2**：3 轮共 150 个请求全部联合达标。

## 单项与基线逐轮结果

| 轮次 | 配置 | TTFT 均值 | TTFT p95 | TPOT 均值 | TPOT p95 | 联合达成率 | 成功请求 | 状态 | 原始记录 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 001-baseline-start | baseline | 1400.99 | 2400.35 | 338.92 | 343.03 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/001-baseline-start/trial.json) |
| 002-single-1 | 1 | 767.92 | 1045.17 | 331.39 | 340.16 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/002-single-1/trial.json) |
| 003-single-2 | 2 | 1406.92 | 2309.86 | 82.40 | 90.37 | 80% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/003-single-2/trial.json) |
| 004-single-3 | 3 | 1423.79 | 2311.55 | 314.82 | 319.28 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/004-single-3/trial.json) |
| 005-single-4 | 4 | 1502.29 | 2689.29 | 341.16 | 345.92 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/005-single-4/trial.json) |
| 006-single-5 | 5 | 2439.51 | 4016.23 | 580.85 | 587.39 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/006-single-5/trial.json) |
| 007-single-6 | 6 | 1416.59 | 2311.38 | 336.66 | 340.49 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/007-single-6/trial.json) |
| 023-baseline-end | baseline | 1407.44 | 2335.44 | 338.50 | 342.13 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/023-baseline-end/trial.json) |
| 031-baseline-final | baseline | 1434.86 | 2344.61 | 339.09 | 342.93 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/031-baseline-final/trial.json) |

## 全部两两组合

| 轮次 | 配置 | TTFT 均值 | TTFT p95 | TPOT 均值 | TPOT p95 | 联合达成率 | 成功请求 | 状态 | 原始记录 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 008-pair-1-2 | 1+2 | 755.83 | 1025.90 | 76.14 | 78.94 | 100% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/008-pair-1-2/trial.json) |
| 009-pair-1-3 | 1+3 | 769.33 | 1029.36 | 310.08 | 318.94 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/009-pair-1-3/trial.json) |
| 010-pair-1-4 | 1+4 | 1105.64 | 1822.11 | 334.98 | 340.66 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/010-pair-1-4/trial.json) |
| 011-pair-1-5 | 1+5 | 1212.35 | 1658.11 | 572.70 | 588.18 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/011-pair-1-5/trial.json) |
| 012-pair-1-6 | 1+6 | 769.67 | 1041.68 | 330.44 | 339.10 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/012-pair-1-6/trial.json) |
| 013-pair-2-3 | 2+3 | 1463.48 | 2360.89 | 79.26 | 87.37 | 74% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/013-pair-2-3/trial.json) |
| 014-pair-2-4 | 2+4 | 1556.49 | 2751.32 | 84.31 | 93.92 | 68% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/014-pair-2-4/trial.json) |
| 015-pair-2-5 | 2+5 | 2452.21 | 4032.78 | 133.32 | 147.08 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/015-pair-2-5/trial.json) |
| 016-pair-2-6 | 2+6 | 1421.50 | 2328.21 | 82.14 | 90.11 | 80% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/016-pair-2-6/trial.json) |
| 017-pair-3-4 | 3+4 | 1490.96 | 2644.74 | 318.18 | 322.73 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/017-pair-3-4/trial.json) |
| 018-pair-3-5 | 3+5 | 2443.69 | 4016.39 | 562.24 | 569.66 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/018-pair-3-5/trial.json) |
| 019-pair-3-6 | 3+6 | 1423.36 | 2304.23 | 316.52 | 320.97 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/019-pair-3-6/trial.json) |
| 020-pair-4-5 | 4+5 | 2326.97 | 4254.15 | 583.56 | 590.71 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/020-pair-4-5/trial.json) |
| 021-pair-4-6 | 4+6 | 1494.99 | 2674.17 | 339.02 | 343.80 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/021-pair-4-6/trial.json) |
| 022-pair-5-6 | 5+6 | 2456.28 | 4035.20 | 583.59 | 590.22 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/022-pair-5-6/trial.json) |

## 追加组合与复测

| 轮次 | 配置 | TTFT 均值 | TTFT p95 | TPOT 均值 | TPOT p95 | 联合达成率 | 成功请求 | 状态 | 原始记录 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 024-validate-pair-1 | 1+2 | 795.70 | 1073.88 | 76.27 | 79.18 | 100% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/024-validate-pair-1/trial.json) |
| 025-validate-pair-2 | 2+6 | 1409.14 | 2311.74 | 82.16 | 89.96 | 80% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/025-validate-pair-2/trial.json) |
| 026-validate-pair-3 | 2+3 | 1416.43 | 2310.76 | 78.32 | 86.20 | 80% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/026-validate-pair-3/trial.json) |
| 027-best-pair-repeat | 1+2 | 770.08 | 1042.56 | 76.35 | 79.12 | 100% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/027-best-pair-repeat/trial.json) |
| 028-triple-1-2-3 | 1+2+3 | 780.21 | 1041.64 | 72.89 | 75.65 | 100% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/028-triple-1-2-3/trial.json) |
| 029-triple-1-2-6 | 1+2+6 | 768.23 | 1040.13 | 76.28 | 79.12 | 100% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/029-triple-1-2-6/trial.json) |
| 030-all-six | 1+2+3+4+5+6 | 1551.54 | 2709.59 | 123.74 | 133.10 | 0% | 50/50 | 有效 | [记录](experiments/ais-bench-50-config-ab/history/20261207T173054Z/trials/030-all-six/trial.json) |

## 保存与边界

- [本次完整清单与配置](experiments/ais-bench-50-config-ab/history/20261207T173054Z/manifest.json)；[共享请求集](experiments/ais-bench-50-config-ab/history/20261207T173054Z/prompts.jsonl)。
- [软件版本与设备映射](experiments/ais-bench-50-config-ab/history/20261207T173054Z/platform.json)；[早期探索记录](experiments/ais-bench-50-config-ab/history/preliminary/manifest.json)。
- 每轮原始记录包含服务配置、实际环境开关、逐请求 TTFT/TPOT/达成标记、AIS-Bench 原始请求数据及日志。
- 统计范围为本次固定共享前缀负载；单轮候选需结合复测轮次理解。失败配置保留，不作为正向结果。
- 早期探索的共享内存堆积/OOM 及初步结果单独归档，不与本矩阵合并计算。
