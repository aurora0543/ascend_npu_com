#!/usr/bin/env python3
"""Package the newest complete experiment result from results/ into results/publish/."""

from __future__ import annotations

import csv
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PUBLISH = RESULTS / "publish"
RUN_PATTERN = re.compile(r"^(experiment\d+|flashcomm)-.+-(\d{8}T\d{6}Z)$")


def is_complete_run(path: Path) -> bool:
    analysis = path / "analysis"
    return all(
        candidate.is_file()
        for candidate in (
            path / "COMPLETE",
            analysis / "COMPLETE",
            analysis / "metrics.csv",
        )
    ) and any(analysis.glob("*-comparison.csv"))


def latest_runs() -> list[tuple[str, Path]]:
    newest: dict[str, tuple[datetime, Path]] = {}
    for path in RESULTS.iterdir():
        match = RUN_PATTERN.match(path.name)
        if not match or not path.is_dir() or not is_complete_run(path):
            continue
        experiment, stamp = match.groups()
        date = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        if experiment not in newest or date > newest[experiment][0]:
            newest[experiment] = (date, path)
    if not newest:
        raise SystemExit(f"No complete experiment runs found under {RESULTS}")
    return [(key, item[1]) for key, item in sorted(newest.items())]


def main() -> None:
    selected = latest_runs()
    PUBLISH.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_name = f"experiment-results-{stamp}.zip"
    with tempfile.TemporaryDirectory(prefix="publish-", dir=PUBLISH) as tmp_name:
        staging = Path(tmp_name)
        manifest_rows = []
        for experiment, source in selected:
            destination = staging / experiment / source.name
            destination.mkdir(parents=True)
            # Analysis products are the publishable results. Keep run identity and
            # completion/quality markers, but leave multi-gigabyte profiler traces
            # and other raw capture artifacts in the original run directory.
            shutil.copytree(source / "analysis", destination / "analysis")
            for name in (
                "COMPLETE",
                "run_metadata.txt",
                "run_summary.md",
                "quality.json",
                "QUALITY_FAILED",
                "PRECISION_DIVERGENCE",
            ):
                artifact = source / name
                if artifact.is_file():
                    shutil.copy2(artifact, destination / name)
            manifest_rows.append((experiment, source.name))
        with (staging / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("experiment", "source_run"))
            writer.writerows(manifest_rows)
        archive_tmp = PUBLISH / f".{archive_name}.tmp"
        with zipfile.ZipFile(archive_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for file in sorted(staging.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(staging).as_posix())
        archive_tmp.replace(PUBLISH / archive_name)
    print(f"Published: {PUBLISH / archive_name}")
    for experiment, source in selected:
        print(f"{experiment}: {source.name}")


if __name__ == "__main__":
    main()
