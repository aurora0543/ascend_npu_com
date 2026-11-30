#!/usr/bin/env python3
"""Remove only orphaned MindIE shared-memory files whose owner PID is gone."""
import re
from pathlib import Path

PATTERN = re.compile(r"^(\d+)_0_(?:execute_error_response|execute_request|execute_response|"
                    r"recover_command_request|recover_command_response|shared_sync_link_request|"
                    r"shared_sync_link_response|transfer_request|transfer_response)$")

def main():
    root = Path("/dev/shm")
    removed = 0
    for entry in root.iterdir():
        match = PATTERN.fullmatch(entry.name)
        if not match or Path("/proc", match.group(1)).exists():
            continue
        try:
            entry.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    print(f"Removed {removed} orphaned MindIE shared-memory files")

if __name__ == "__main__":
    main()
