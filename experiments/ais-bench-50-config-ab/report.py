"""Build a reviewable comparison table from selected AIS-Bench runs."""
import csv
import json
import sys
from pathlib import Path


def main():
    destination = Path(__file__).parent
    rows = []
    reference = None
    for arg in sys.argv[1:]:
        root = Path(arg).resolve()
        inputs = (root / "prompts.jsonl").read_bytes()
        if reference is None:
            reference = inputs
        if inputs != reference:
            raise ValueError(f"Input workload differs: {root}")
        data = json.loads((root / "slo_summary.json").read_text())
        meta = dict(line.split("=", 1) for line in (root / "run_metadata.txt").read_text().splitlines() if "=" in line)
        def oom_count(name):
            path = root / name
            if path.exists():
                for line in path.read_text().splitlines():
                    if line.startswith("oom_kill "):
                        return int(line.split()[1])
            return None
        before, after = oom_count("memory_before.txt"), oom_count("memory_after.txt")
        memory_check = "未记录"
        if before is not None and after is not None:
            memory_check = f"OOM +{after-before}" if after > before else "OOM 无新增"
        rows.append(dict(
            profile=meta["profile"], requests=data["requests"], success=data["success"],
            memory_check=memory_check,
            ttft_p95_ms=round(data["ttft_ms"]["p95"], 3) if data["ttft_ms"] else None,
            tpot_p95_ms=round(data["tpot_ms"]["p95"], 3) if data["tpot_ms"] else None,
            ttft_pass_rate=data["ttft_pass_rate"], tpot_pass_rate=data["tpot_pass_rate"],
            both_pass_rate=data["both_pass_rate"], source=str(root),
        ))
    with (destination / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# AIS-Bench 50 并发实测", "",
             "相同固定请求集，50 并发、每条输出上限 128 token。仅验收 TTFT、TPOT 和请求达成率。",
             "达成率阈值：TTFT ≤ 2000 ms、TPOT ≤ 100 ms；两项同时满足才计入联合达成率。",
             "各行是独立运行，重复测量保留为多行，不挑选最好一轮。单轮不足以证明稳定性。", "",
             "| 配置 | 成功请求 | TTFT p95 ms | TPOT p95 ms | TTFT 达成率 | TPOT 达成率 | 联合达成率 | 内存检查 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        ttft = f"{r['ttft_p95_ms']:.3f}" if r['ttft_p95_ms'] is not None else "无有效样本"
        tpot = f"{r['tpot_p95_ms']:.3f}" if r['tpot_p95_ms'] is not None else "无有效样本"
        lines.append(f"| {r['profile']} | {r['success']}/{r['requests']} | {ttft} | {tpot} | {r['ttft_pass_rate']:.0%} | {r['tpot_pass_rate']:.0%} | {r['both_pass_rate']:.0%} | {r['memory_check']} |")
    lines.extend(["", "配置及替代方法边界见 [README](README.md)。原始结果目录逐行记录于 [comparison.csv](comparison.csv)。",
                  "早期多轮启停出现孤儿共享内存堆积及 OOM；失败组保留于表中，不能解释为该配置的时延性能。清理后复测记录 OOM 增量。",
                  "运行中没有启用通信 profiler。请求侧结果不用于声称通信开销降低。", ""])
    (destination / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
