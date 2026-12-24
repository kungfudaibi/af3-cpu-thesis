"""Measure each candidate input once using the existing AF3 v3.0.5 CPU runner."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import run_v305_1tce as baseline


INPUTS = Path("/inputs")
RESULTS = Path("/results")
MANIFEST = INPUTS / "asc25_input_inventory.json"
TRIAL_TIMEOUT_SECONDS = 90 * 60


def input_cases():
    inventory = json.loads(MANIFEST.read_text())
    cases = []
    for sample in inventory["samples"]:
        name = sample["name"]
        if not re.fullmatch(r"\d+aa_[0-9A-Z]{4}", name) or sample["seeds"] != [1]:
            raise ValueError(f"Unexpected candidate input metadata: {name}")
        cases.append({
            "name": name,
            "residues": sample["chains"][0]["length"],
            "sha256": sample["sha256"],
        })
    if len(cases) != 12 or len({case["name"] for case in cases}) != 12:
        raise ValueError("Expected 12 distinct candidate inputs")
    return sorted(cases, key=lambda case: case["residues"])


def verify_input(case):
    path = INPUTS / "processed" / f"{case['name']}.json"
    baseline.wait_for_asset(path, time.monotonic() + 15 * 60)
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != case["sha256"]:
            raise ValueError(f"Input checksum mismatch: {case['name']}")


def oom_kills():
    events = Path("/sys/fs/cgroup/memory.events")
    if events.is_file():
        return int(dict(line.split() for line in events.read_text().splitlines()).get("oom_kill", "0"))
    return 0


def trial(name, cpus):
    baseline.INPUT = INPUTS / "processed" / f"{name}.json"
    baseline.JOB_NAME = name
    run_dir = RESULTS / name
    cache = RESULTS / "cache" / name
    if baseline.count_cache(cache):
        raise ValueError(f"Expected an empty compilation cache for {name}")
    baseline.run_trial(
        run_dir, cpus, False, cache, "", timeout=TRIAL_TIMEOUT_SECONDS
    )


def main():
    cpus = sorted(os.sched_getaffinity(0))
    if cpus != list(range(10)):
        raise ValueError(f"Expected the existing NUMA 0 CPU set 0-9, got {cpus}")
    cases = input_cases()
    state = {
        "status": "starting",
        "revision": "78618da18df7caddc017e3f1ddfb7f876e8c764c",
        "image_id": os.environ["AF3_IMAGE_ID"],
        "weight_sha256": baseline.WEIGHTS_SHA256,
        "assigned_cpus": cpus,
        "numa_node": 0,
        "memory_limit_gib": 32,
        "eigen": False,
        "cache_state": "fresh per input",
        "timeout_seconds": TRIAL_TIMEOUT_SECONDS,
        "cases": cases,
        "runs": [],
    }
    report = RESULTS / "summary.json"
    if report.exists():
        raise FileExistsError(f"Results directory already has a suite: {report}")

    def save():
        state["counts"] = dict(Counter(run["status"] for run in state["runs"]))
        temporary = report.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(report)

    save()
    try:
        baseline.prepare_runtime(state, save)
        for case in cases:
            name = case["name"]
            run = {**case}
            state.update(status="waiting_input", active_run=name)
            save()
            try:
                verify_input(case)
            except (TimeoutError, ValueError) as error:
                run.update(status="input_unavailable", error=str(error))
                state["runs"].append(run)
                save()
                continue
            state["status"] = "waiting_resources"
            save()
            try:
                run["resources_at_start"] = baseline.wait_for_idle(cpus)
            except TimeoutError as error:
                run.update(status="resources_unavailable", error=str(error))
                state["runs"].append(run)
                save()
                continue
            started = time.monotonic()
            previous_oom_kills = oom_kills()
            state["status"] = "running"
            save()
            worker_log = RESULTS / f"{name}.worker.log"
            with worker_log.open("x") as log:
                result = subprocess.run(
                    [sys.executable, __file__, "--trial", name],
                    stdout=log, stderr=subprocess.STDOUT,
                )
            run["attempt_seconds"] = round(time.monotonic() - started, 3)
            run["worker_exit_code"] = result.returncode
            if result.returncode == 0:
                metrics = json.loads((RESULTS / name / "metrics.json").read_text())
                metrics.pop("correctness")  # The single run is checked for valid outputs.
                run.update(metrics, status="complete", validated_samples=5)
                log_text = (RESULTS / name / "run.log").read_text()
                bucket = re.search(r"Got bucket size (\d+) for input with (\d+) tokens", log_text)
                if bucket:
                    run.update(bucket_tokens=int(bucket[1]), effective_tokens=int(bucket[2]))
            elif oom_kills() > previous_oom_kills:
                run["status"] = "cgroup_oom"
            else:
                footer = worker_log.read_text()[-2000:]
                run["status"] = "timeout" if "subprocess.TimeoutExpired" in footer else "failed"
            state["runs"].append(run)
            print(f"{name}: {run['status']} ({run['attempt_seconds']:.1f} s)", flush=True)
            save()
        state["status"] = "complete" if state["counts"] == {"complete": len(cases)} else "complete_with_failures"
    except Exception as error:
        state.update(status="stopped", error=str(error))
        raise
    finally:
        state.pop("active_run", None)
        save()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--trial"]:
        trial(sys.argv[2], sorted(os.sched_getaffinity(0)))
    else:
        main()
