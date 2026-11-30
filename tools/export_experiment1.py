"""Export and verify device 1 HCCL data for each prefix-cache ABBA arm."""
import os
from pathlib import Path
import sqlite3
import subprocess
import sys


def arm_profiles(run):
    folders = sorted(run.glob("*_r*_[a-d]_msprof"))
    if not folders or len(folders) % 4:
        raise ValueError(f"Expected complete ABBA sets in {run}")
    rounds = len(folders) // 4
    expected = {f"{arm}_r{index:02d}_{position}_msprof"
                for index in range(1, rounds + 1)
                for arm, position in (("baseline", "a"), ("prefix_cache", "b"),
                                      ("prefix_cache", "c"), ("baseline", "d"))}
    if {folder.name for folder in folders} != expected:
        raise ValueError(f"Missing or unexpected ABBA arms in {run}")
    for folder in folders:
        profiles = [p for p in folder.glob("PROF_*") if (p / "device_1").is_dir()]
        if len(profiles) != 1:
            raise ValueError(f"Expected one device_1 profile in {folder}, found {len(profiles)}")
        yield folder, profiles[0]


def database(profile):
    return profile / "device_1/sqlite/hccl_single_device.db"


def verify(profile):
    path = database(profile)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing HCCL database at {path}; run tools/export_experiment1.sh")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        if conn.execute("SELECT 1 FROM HcclOpReport WHERE op_type GLOB 'hcom_*' LIMIT 1").fetchone() is None:
            raise ValueError(f"No HCCL operations in {path}")


def main(run):
    budget = int(os.getenv("EXPORT_TIMEOUT_SECONDS", "600"))
    if budget < 1:
        raise ValueError("EXPORT_TIMEOUT_SECONDS must be positive")
    for _, profile in arm_profiles(run):
        path = database(profile)
        if not path.is_file() or not path.stat().st_size:
            print(f"Exporting {profile}", flush=True)
            subprocess.run([os.getenv("MSPROF_BIN") or "msprof", "--export=on",
                            f"--output={profile.resolve()}"], timeout=budget, check=True)
        verify(profile)
        print(path)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        sys.exit(f"Export failed: {exc}")
