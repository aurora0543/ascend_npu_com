"""Submission order for two independent, already-ready TP reductions."""


def submission_order(ready, policy):
    if policy not in {"fifo", "critical-first"}:
        raise ValueError(f"Unsupported policy: {policy}")
    if len(ready) != len(set(ready)) or "critical" not in ready:
        raise ValueError("Expected unique ready IDs including critical")
    if policy == "fifo":
        return tuple(ready)
    return ("critical", *(name for name in ready if name != "critical"))
