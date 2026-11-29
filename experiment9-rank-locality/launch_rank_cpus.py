#!/usr/bin/env python3
"""Bind each torchrun worker before starting its inference process."""
import argparse
import os


def cpu_list(value):
    result = set()
    for field in value.split(","):
        bounds = field.split("-")
        if len(bounds) > 2 or not all(part.isdecimal() for part in bounds):
            raise ValueError(f"Invalid CPU range: {field}")
        first, last = int(bounds[0]), int(bounds[-1])
        if last < first:
            raise ValueError(f"Reversed CPU range: {field}")
        result.update(range(first, last + 1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-cpus", required=True, help="CPU lists in LOCAL_RANK order, separated by /")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- python inference_script.py ...")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide a worker command")
    try:
        masks = [cpu_list(group) for group in args.rank_cpus.split("/")]
        rank = int(os.environ["LOCAL_RANK"])
        size = int(os.environ["LOCAL_WORLD_SIZE"])
        if len(masks) != size or not 0 <= rank < size:
            raise ValueError("Rank masks must match LOCAL_WORLD_SIZE and LOCAL_RANK")
        if sum(map(len, masks)) != len(set.union(*masks)):
            raise ValueError("Use disjoint CPU lists for the rank placement comparison")
        mask = masks[rank]
        permitted = os.sched_getaffinity(0)
        if not mask <= permitted:
            raise ValueError(f"CPUs unavailable to rank {rank}: {sorted(mask - permitted)}")
        os.sched_setaffinity(0, mask)
        actual = os.sched_getaffinity(0)
        if actual != mask:
            raise ValueError(f"Unexpected effective CPU mask: {sorted(actual)}")
    except (AttributeError, KeyError, ValueError, OSError) as exc:
        parser.exit(2, f"CPU placement failed: {exc}\n")
    print(f"LOCAL_RANK={rank} PID={os.getpid()} CPUs={sorted(actual)}", flush=True)
    os.environ["BIND_CPU"] = "0"
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
