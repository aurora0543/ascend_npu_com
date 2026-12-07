"""Remove MindIE IPC files only when their owning process has exited."""
import re
from pathlib import Path

PATTERN = re.compile(
    r"^(\d+)_\d+_(?:execute_error_response|execute_request|execute_response|"
    r"recover_command_request|recover_command_response|shared_sync_link_request|"
    r"shared_sync_link_response|transfer_request|transfer_response)$"
)


if __name__ == "__main__":
    removed = 0
    for entry in Path("/dev/shm").iterdir():
        match = PATTERN.fullmatch(entry.name)
        if not match or Path("/proc", match.group(1)).exists():
            continue
        try:
            entry.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    print(f"Removed {removed} orphaned MindIE IPC files (all instance indices)")
