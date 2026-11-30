"""Bound an experiment's wall time and clean up its own workers."""
import ctypes
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def adopted_children():
    # Linux reparents detached grandchildren here after their parent exits.
    path = Path("/proc/thread-self/children")
    return [int(pid) for pid in path.read_text().split()] if path.exists() else []


def finish(proc):
    for sig, grace in ((signal.SIGTERM, 8), (signal.SIGKILL, 4)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            proc.poll()
            children = adopted_children()
            for pid in children:
                try:
                    os.kill(pid, sig)
                    if pid != proc.pid:
                        os.waitpid(pid, os.WNOHANG)
                except (ProcessLookupError, ChildProcessError):
                    pass
            try:
                os.killpg(proc.pid, 0)
            except PermissionError:
                if sys.platform != "darwin":
                    raise
                # Darwin can report EPERM for a group containing only zombies.
                listing = subprocess.check_output(["ps", "-axo", "pgid=,stat="], text=True)
                if not any(group == str(proc.pid) and not state.startswith("Z")
                           for group, state in (line.split() for line in listing.splitlines())):
                    return True
            except ProcessLookupError:
                if not children:
                    return True
            time.sleep(0.1)
    print("Workers still present after SIGKILL; inspect the container before retrying.", file=sys.stderr)
    return False


def main(script, *args):
    timeout = int(os.getenv("RUN_TIMEOUT_SECONDS", "7200"))
    if timeout < 1:
        raise ValueError("RUN_TIMEOUT_SECONDS must be positive")
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    results.mkdir(exist_ok=True)
    with (results / ".experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another experiment holds the lock in this checkout.", file=sys.stderr)
            return 75
        if sys.platform == "linux":
            if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0 or not Path("/proc/thread-self/children").is_file():
                raise RuntimeError("Linux child subreaper and procfs children support required")
        stopped = []
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda number, frame: stopped.append(number))
        env = dict(os.environ, ASCEND_GUARDED_SCRIPT=str(Path(script).resolve()))
        reserve = int(os.getenv("MIN_RESULTS_FREE_MIB", "1024")) * 1024 ** 2
        if reserve < 0:
            raise ValueError("MIN_RESULTS_FREE_MIB must be nonnegative")
        def low_space():
            return shutil.disk_usage(results).free < reserve

        if low_space():
            print(f"Insufficient free space on {results}: reserve {reserve} bytes", file=sys.stderr)
            return 73
        proc = subprocess.Popen(["bash", script, *args], start_new_session=True, env=env)
        deadline = time.monotonic() + timeout
        next_space_check = time.monotonic() + 2
        disk_full = False
        try:
            while proc.poll() is None and not stopped and time.monotonic() < deadline:
                if time.monotonic() >= next_space_check:
                    disk_full = low_space()
                    if disk_full:
                        break
                    next_space_check = time.monotonic() + 2
                time.sleep(0.2)
            if stopped:
                status = 128 + stopped[0]
            elif disk_full:
                print(f"Free space below reserve on {results}; stopping collection", file=sys.stderr)
                status = 73
            elif proc.returncode is None:
                print(f"Experiment exceeded {timeout}s", file=sys.stderr)
                status = 124
            else:
                status = proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
        finally:
            clean = finish(proc)
        return status or (0 if clean else 1)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
