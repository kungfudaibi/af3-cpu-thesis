"""Replay three scheduler faults against one synthetic CPU slot."""

from collections import Counter
import json


def replay(recoverable):
    accepted = set()
    workers = set()
    attempts = {}
    totals = Counter()
    trace = []

    def submit(task, worker):
        if recoverable and (task in accepted or workers):
            trace.append(["skip", task, worker])
            return
        attempts[worker] = (task, "running")
        workers.add(worker)
        if len(workers) > 1:
            totals["overlapping_slot_allocations"] += 1
        trace.append(["start", task, worker])

    def complete(worker):
        task, state = attempts[worker]
        workers.discard(worker)
        attempts.pop(worker)
        if recoverable and (state == "expired" or task in accepted):
            trace.append(["discard", task, worker])
            return
        if any(event[0:2] == ["accept", task] for event in trace):
            totals["duplicate_accepts"] += 1
        accepted.add(task)
        trace.append(["accept", task, worker])

    # Duplicate submission while the original attempt still occupies the slot.
    submit("a", "a1")
    submit("a", "a2")
    complete("a1")
    if "a2" in attempts:
        complete("a2")

    # The receipt was accepted, but the producer lost its acknowledgement.
    before_restart = accepted.copy()
    if not recoverable:
        accepted.clear()
    totals["lost_accepted_checkpoints"] = len(before_restart - accepted)
    submit("a", "a3")
    if "a3" in attempts:
        complete("a3")

    # On timeout, the previous attempt can still occupy the real CPU slot.
    submit("b", "b1")
    attempts["b1"] = ("b", "expired")
    submit("b", "b2")
    complete("b1")
    if recoverable:
        submit("b", "b2")
    complete("b2")

    return {
        "duplicate_accepts": totals["duplicate_accepts"],
        "overlapping_slot_allocations": totals["overlapping_slot_allocations"],
        "lost_accepted_checkpoints": totals["lost_accepted_checkpoints"],
        "accepted_tasks": sorted(accepted),
        "trace": trace,
    }


def main():
    naive, recoverable = replay(False), replay(True)
    checks = {
        key: naive[key] > 0 and recoverable[key] == 0
        for key in ("duplicate_accepts", "overlapping_slot_allocations",
                    "lost_accepted_checkpoints")
    }
    checks["both_tasks_finish"] = recoverable["accepted_tasks"] == ["a", "b"]
    if not all(checks.values()):
        raise RuntimeError(f"Replay regression: {checks}")
    print(json.dumps({"scope": "synthetic protocol replay", "checks": checks,
                      "naive": naive, "recoverable": recoverable}, indent=2))


if __name__ == "__main__":
    main()
