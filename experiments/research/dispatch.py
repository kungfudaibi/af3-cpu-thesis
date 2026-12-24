"""Dispatch a bounded CPU research batch through the existing Mac DeepSeek harness."""

import argparse
import json
from pathlib import Path
import sys


QUESTIONS = {
    "af3-eigen": (
        "Use Python to reproduce the paired median wall reduction, median model-stage "
        "reduction and median CPU-time reduction from these six fixed-affinity 10-core "
        "warm-cache AB/BA pairs. Each tuple is wall on/off, model on/off, CPU on/off in seconds: "
        "(337.494,240.716,320.38,225.21,1354.327,1284.754), "
        "(334.299,240.177,319.29,224.61,1351.502,1282.921), "
        "(335.512,240.139,320.03,224.61,1354.679,1282.564), "
        "(336.201,241.127,320.65,225.61,1351.497,1285.136), "
        "(337.309,240.894,321.63,225.22,1353.946,1284.696), "
        "(336.584,240.276,321.50,224.63,1354.674,1282.720). "
        "Observed peak thread counts for two other on/off pairs were 60/60 and 39/39. "
        "One fixed 107-residue case. Report the measured differences, distinguish "
        "wall time from CPU time, and design one experiment that separates a changed "
        "compiled execution path from host scheduling/oversubscription. Do not launch AF3."
    ),
    "scheduler-replay": (
        "Build and execute a small deterministic Python simulation for a CPU experiment "
        "queue. Replay duplicate submission, controller restart following acceptance "
        "but before acknowledgement, and a worker timing out then recovering. Record "
        "assertions for one accepted result per task ID, no double use of a CPU slot, "
        "and preservation of already accepted trials. Use simulated events and label "
        "the result as a protocol replay. Compare a simple submit-and-retry model "
        "against stable task IDs plus accepted checkpoints. No device benchmark."
    ),
}
SCOPE = (
    "One isolated CPU-only task. Read only the evidence in this task. Use standard "
    "Python and synthetic data or the supplied timing summary. Write scripts and "
    "evidence.json only under {job_dir}. Do not use GPUs, load model weights, access "
    "network, credentials, or unrelated files, or push to Git. Finish with commands, "
    "observations, and limitations in the final response."
)
BATCH = "af3-cpu-20261120-pilot-v1"


def validate(response):
    order = response.get("order")
    if (not isinstance(order, list) or len(order) != len(QUESTIONS)
            or any(not isinstance(item, str) for item in order)
            or set(order) != set(QUESTIONS)):
        raise ValueError("DeepSeek must assign both registered questions exactly once.")
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harness", type=Path, help="Path to the Mac vendor harness")
    parser.add_argument("--node", default="bw1100")
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness.resolve()))
    import manager

    queue = manager.node_queue(args.node)
    queue.mkdir(parents=True, exist_ok=True)
    batch_file = queue / f".{BATCH}.json"
    with manager.lock(queue / f".{BATCH}.lock"):
        if batch_file.exists():
            decision = json.loads(batch_file.read_text())
        else:
            answer = manager.ask(
                "planner",
                "Assign two independent CPU research questions to fresh DeepSeek "
                "worker sessions. Return JSON with order containing both registered "
                "question IDs in dispatch order and a brief reason. "
                + json.dumps(QUESTIONS),
            )
            reason = answer.get("reason")
            decision = {
                "model": manager.MODEL,
                "order": validate(answer),
                "reason": reason[:300] if isinstance(reason, str) else "",
                "jobs": {},
            }
            manager.dump(batch_file, decision)
        for question in validate(decision):
            marker = f"[{BATCH}/{question}]"
            existing = [
                path.parent.name for path in queue.glob("*/task.json")
                if marker in json.loads(path.read_text())["task"]
            ]
            if len(existing) > 1:
                raise ValueError(f"Duplicate dispatch for {question}")
            if existing:
                decision["jobs"][question] = existing[0]
            else:
                folder = manager.submit(
                    args.node,
                    f"RESEARCH_FRESH_V1 RESEARCH_TASK_V1 {marker} {SCOPE} "
                    + QUESTIONS[question],
                    5,
                )
                decision["jobs"][question] = folder.name
            manager.dump(batch_file, decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
