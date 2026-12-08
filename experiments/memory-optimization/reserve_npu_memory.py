#!/usr/bin/env python3
"""Hold NPU allocations to model a fixed amount of available HBM per device."""
import argparse
import signal
import time
import json

import torch
import torch_npu  # noqa: F401

held = []


def stop(*_):
    raise SystemExit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--reserve-gib", type=float, default=18.0)
    parser.add_argument("--available-gib", type=float, help="Leave this amount of actual free HBM after context initialization")
    parser.add_argument('--available-gib-list', help='Per-device physical free-HBM targets, in --devices order')
    parser.add_argument("--ready-file", help="Write device free-memory evidence after all reservations are established")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    chunk = 512 * 1024**2
    records = []
    targets=[float(x) for x in args.available_gib_list.split(',')] if args.available_gib_list else None
    device_ids=list(map(int,args.devices.split(',')))
    if targets and len(targets)!=len(device_ids):raise ValueError('Target count differs from devices')
    for device_index, device in enumerate(device_ids):
        torch.npu.set_device(device)
        torch.npu.init()
        free_before, total = torch.npu.mem_get_info(device)
        target=targets[device_index] if targets else args.available_gib
        each = max(0, free_before - int(target * 1024**3)) if target is not None else int(args.reserve_gib * 1024**3)
        # Round allocation upwards to the allocator's 2 MiB granularity.
        each = (each + 2 * 1024**2 - 1) // (2 * 1024**2) * (2 * 1024**2)
        allocated = 0
        while allocated < each:
            size = min(chunk, each - allocated)
            tensor = torch.empty(size, dtype=torch.uint8, device=f"npu:{device}")
            held.append(tensor)
            allocated += size
        torch.npu.synchronize(device)
        free_after, _ = torch.npu.mem_get_info(device)
        records.append(dict(device=device, total_bytes=total, free_before_bytes=free_before,
                            reserved_tensor_bytes=allocated, free_after_bytes=free_after))
        print(f"NPU{device}: reserved {allocated / 1024**3:.2f} GiB", flush=True)
    if args.ready_file:
        from pathlib import Path
        Path(args.ready_file).write_text(json.dumps(records, indent=2) + "\n")
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
