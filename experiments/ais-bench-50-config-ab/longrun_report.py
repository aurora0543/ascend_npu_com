"""Render the root report after each checkpoint without choosing best samples."""
import csv
import json
import argparse
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def fmt(value):
    return f"{value:.2f}" if value is not None else "—"


def trial_row(trial):
    metrics = trial.get("metrics", {})
    ttft, tpot = metrics.get("ttft_ms") or {}, metrics.get("tpot_ms") or {}
    status = {"pending": "待运行", "running": "运行中", "complete": "有效", "failed": "失败/校验未通过"}[trial["status"]]
    archive = trial.get("archive")
    source = f"[记录]({archive}/trial.json)" if archive else "—"
    joint = f"{metrics['both_pass_rate']:.0%}" if "both_pass_rate" in metrics else "—"
    count = f"{metrics.get('success', 0)}/{metrics.get('requests', 0)}" if metrics else "—"
    return (f"| {trial['id']} | {trial['profile']} | {fmt(ttft.get('mean'))} | {fmt(ttft.get('p95'))} | "
            f"{fmt(tpot.get('mean'))} | {fmt(tpot.get('p95'))} | {joint} | {count} | {status} | {source} |")


def main(manifest_path, report_path=None, comparison_path=None):
    manifest = json.loads(Path(manifest_path).read_text())
    trials = manifest["trials"]
    completed = [t for t in trials if t["status"] == "complete"]
    baseline = [t for t in completed if not t["factors"]]
    bttft = statistics.median(t["metrics"]["ttft_ms"]["p95"] for t in baseline) if baseline else None
    btpot = statistics.median(t["metrics"]["tpot_ms"]["p95"] for t in baseline) if baseline else None
    bjoint = statistics.median(t["metrics"]["both_pass_rate"] for t in baseline) if baseline else None
    status = "已完成执行，逐轮数据已归档" if manifest["status"] == "complete" else "运行中，结果逐轮保存"
    history = str(Path(manifest["history"]).relative_to(REPO))
    lines = ["# AIS-Bench 50 并发实验报告", "",
             f"状态：{status}。测量记录更新时间：{manifest['updated_utc']}（测试机 UTC 时钟）。",
             f"已执行 {sum(t['status'] in {'complete','failed'} for t in trials)}/{len(trials)} 轮；有效 {len(completed)} 轮。",
             "",
             "| 测试口径 | 设置 |", "|---|---|",
             f"| 模型/设备 | {json.loads((Path(manifest['history']) / 'platform.json').read_text()).get('model_name', 'Qwen2.5-7B-Instruct').removesuffix(' FP16')} FP16；2 个 Ascend 310P3 芯片（板卡 0、chip 0/1）；MindIE 3.1.0 |",
             "| 请求 | AIS-Bench 流式接口；客户端并发 50；每轮 50 请求；相同共享前缀输入；输出上限 128 token |",
             "| TTFT / TPOT | 首 token 时延 / 请求平均每输出 token 时延，单位 ms；展示均值和 p95 |",
             "| 联合达成率 | 所有提交请求中 TTFT ≤ 2000 ms 且 TPOT ≤ 100 ms 的比例；失败和无效请求不计达标 |",
             "| 有效轮次 | 50/50 成功、实测最大并发 50、每条输出 128 token、OOM 无新增 |",
             "| 资源前提 | 每轮清理所属进程已退出的 MindIE IPC；检查共享内存及 OOM 增量 |",
             "| 采集范围 | 不启用通信 profiler；原始 AIS-Bench 记录、配置和失败日志逐轮归档 |",
             "",
             "## 单项方法", "",
             "| 编号 | 本轮实际配置/方法 |", "|---|---|"]
    for key, description in manifest["treatments"].items():
        lines.append(f"| {key} | {description} |")
    lines.extend(["", "实验 3–6 按可运行服务能力调整方法，与旧实验实现的区别见[运行说明](experiments/ais-bench-50-config-ab/README.md)。", "",
                  "## 正向组合及复测", "",
                  "同一配置全部有效轮次一起汇总；p95 列为各轮 p95 的中位数，达成率列给出各轮范围，不挑最好一轮。",
                  "候选包括：联合达成率提高；或 TTFT/TPOT 至少一项改善 5% 且另一项回退不超过 5%。时延改善但未联合达标会单独标明。", "",
                  "| 配置 | 有效轮数/执行轮数 | TTFT p95 ms | TPOT p95 ms | 联合达成率范围 | TTFT 变化 | TPOT 变化 | 结果类型 |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"])
    if baseline:
        rates = [t["metrics"]["both_pass_rate"] for t in baseline]
        lines.append(f"| 基线 | {len(baseline)}/{sum(not t['factors'] and t['status'] in {'complete','failed'} for t in trials)} | {fmt(bttft)} | {fmt(btpot)} | {min(rates):.0%}–{max(rates):.0%} | — | — | 参考 |")
    groups = {}
    for trial in completed:
        if len(trial["factors"]) >= 2:
            groups.setdefault(tuple(trial["factors"]), []).append(trial)
    positive = []
    for factors, members in groups.items():
        ttft = statistics.median(t["metrics"]["ttft_ms"]["p95"] for t in members)
        tpot = statistics.median(t["metrics"]["tpot_ms"]["p95"] for t in members)
        rates = [t["metrics"]["both_pass_rate"] for t in members]
        improvement = baseline and (ttft <= bttft*.95 or tpot <= btpot*.95) and ttft <= bttft*1.05 and tpot <= btpot*1.05
        if baseline and (statistics.median(rates) > bjoint or improvement):
            attempts = sum(tuple(t["factors"]) == factors and t["status"] in {"complete", "failed"} for t in trials)
            positive.append((factors, len(members), attempts, ttft, tpot, min(rates), max(rates)))
    positive.sort(key=lambda r: (-r[5], -r[1], r[4], r[3]))
    for factors, valid, attempts, ttft, tpot, low, high in positive:
        kind = "全部请求联合达标" if low == 1 else "联合达成率提高" if low > bjoint else "时延改善，未全部联合达标"
        if ttft > bttft*1.05 or tpot > btpot*1.05:
            kind += "，存在时延回退"
        lines.append(f"| {'+'.join(factors)} | {valid}/{attempts} | {fmt(ttft)} | {fmt(tpot)} | {low:.0%}–{high:.0%} | {(ttft/bttft-1):+.1%} | {(tpot/btpot-1):+.1%} | {kind} |")
    if not positive:
        lines.append("| 暂无已验证候选 | — | — | — | — | — | — | — |")
    repeated_pass = [r for r in positive if r[1] >= 2 and r[1] == r[2] and r[5] == 1.0]
    if repeated_pass:
        selected = repeated_pass[0]
        lines.extend(["", f"本负载下优先复现 **{'+'.join(selected[0])}**：{selected[1]} 轮共 {selected[1]*50} 个请求全部联合达标。"])
    header = ["| 轮次 | 配置 | TTFT 均值 | TTFT p95 | TPOT 均值 | TPOT p95 | 联合达成率 | 成功请求 | 状态 | 原始记录 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for title, phases in (("单项与基线逐轮结果", {"single", "baseline"}),
                          ("全部两两组合", {"pair"}),
                          ("追加组合与复测", {"combination", "validation"})):
        lines.extend(["", f"## {title}", "", *header])
        lines.extend(trial_row(t) for t in trials if t["phase"] in phases)
    if manifest.get("interrupted_attempts"):
        lines.extend(["", "## 中断后保留的尝试", "", *header])
        lines.extend(trial_row(t) for t in manifest["interrupted_attempts"])
    lines.extend(["", "## 保存与边界", "",
                  f"- [本次完整清单与配置]({history}/manifest.json)；[共享请求集]({history}/prompts.jsonl)。",
                  f"- [软件版本与设备映射]({history}/platform.json)；[早期探索记录](experiments/ais-bench-50-config-ab/history/preliminary/manifest.json)。",
                  "- 每轮原始记录包含服务配置、实际环境开关、逐请求 TTFT/TPOT/达成标记、AIS-Bench 原始请求数据及日志。",
                  "- 统计范围为本次固定共享前缀负载；单轮候选需结合复测轮次理解。失败配置保留，不作为正向结果。",
                  "- 早期探索的共享内存堆积/OOM 及初步结果单独归档，不与本矩阵合并计算。", ""])
    (Path(report_path) if report_path else REPO / "AIS_BENCH_50_REPORT.md").write_text("\n".join(lines))
    flat = []
    for t in trials:
        m = t.get("metrics", {})
        flat.append(dict(trial=t["id"], factors="+".join(t["factors"]) or "baseline",
                         phase=t["phase"], status=t["status"], requests=m.get("requests"), success=m.get("success"),
                         ttft_mean_ms=(m.get("ttft_ms") or {}).get("mean"),
                         ttft_p95_ms=(m.get("ttft_ms") or {}).get("p95"),
                         tpot_mean_ms=(m.get("tpot_ms") or {}).get("mean"),
                         tpot_p95_ms=(m.get("tpot_ms") or {}).get("p95"),
                         both_pass_rate=m.get("both_pass_rate"), oom_delta=t.get("oom_delta"),
                         measured_max_concurrency=t.get("measured_max_concurrency"),
                         output_tokens_min=m.get("output_tokens_min"), output_tokens_max=m.get("output_tokens_max"),
                         archive=t.get("archive"), failure_reason=t.get("failure_reason", "")))
    with (Path(comparison_path) if comparison_path else HERE / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=flat[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    (HERE / "results.md").write_text("# 本次长期实验\n\n完整报告见仓库根目录 [AIS_BENCH_50_REPORT.md](../../AIS_BENCH_50_REPORT.md)。\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--report")
    parser.add_argument("--comparison")
    args = parser.parse_args()
    main(args.manifest, args.report, args.comparison)
