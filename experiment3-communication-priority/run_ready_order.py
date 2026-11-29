"""TP=2 scheduling reference. Run with torchrun on two NPUs."""
import json
import os
import time

import torch
import torch_npu
import torch.distributed as dist

from ready_order import submission_order


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 2:
            raise ValueError("Two ranks required")
        # Both inputs are ready before the scheduling decision. Both ranks use the same IDs.
        ready = ("bulk", "critical")
        for turn, policy in enumerate(("fifo", "critical-first", "critical-first", "fifo")):
            buffers = {name: torch.full((n,), rank + offset, device="npu", dtype=torch.float16)
                       for name, n, offset in (("bulk", 1048576, 1), ("critical", 4096, 2))}
            order = submission_order(ready, policy)
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            for name in order:
                dist.all_reduce(buffers[name])
                if name == "critical":
                    # This read is the consumer boundary in BOTH arms.
                    value = buffers[name][0].item()
                    critical_ms = 1000 * (time.perf_counter() - start)
                    if value != 5:
                        raise RuntimeError("Wrong critical result")
            torch.npu.synchronize()
            end_ms = 1000 * (time.perf_counter() - start)
            if not all(torch.all(buffers[k] == v).item() for k, v in (("bulk", 3), ("critical", 5))):
                raise RuntimeError("Reduction mismatch")
            print(json.dumps(dict(rank=rank, turn=turn, policy=policy, order=order,
                                  critical_host_read_ms=critical_ms, end_ms=end_ms)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
