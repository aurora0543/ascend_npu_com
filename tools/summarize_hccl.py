#!/usr/bin/env python3
"""Export per-device HCCL summary rows from CANN msprof collection folders."""

import argparse
import csv
import sqlite3
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path, help="msprof output folder (recursively searched)")
    parser.add_argument("--output", type=Path, required=True, help="destination CSV")
    parser.add_argument("--device", default="device_1", help="device folder to select, e.g. device_1")
    parser.add_argument("--label", default=None, help="arm label; defaults to profile folder name")
    args = parser.parse_args()

    dbs = sorted(args.profile_dir.rglob("hccl_single_device.db"))
    dbs = [p for p in dbs if p.parent.parent.name == args.device]
    if not dbs:
        parser.error(f"no hccl_single_device.db found for {args.device} under {args.profile_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["label", "device", "profile_db", "collective", "count", "total_time_ns",
              "avg_time_ns", "max_time_ns"]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for db_path in dbs:
            conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT op_type, occurrences, total_time, avg, max "
                    "FROM HcclOpReport ORDER BY op_type"
                )
                for op, count, total, average, maximum in rows:
                    writer.writerow({
                        "label": args.label or args.profile_dir.name,
                        "device": args.device,
                        "profile_db": db_path,
                        "collective": op,
                        "count": count,
                        "total_time_ns": total,
                        "avg_time_ns": average,
                        "max_time_ns": maximum,
                    })
            finally:
                conn.close()
    print(f"Wrote HCCL summaries from {len(dbs)} database(s) to {args.output}")


if __name__ == "__main__":
    main()
