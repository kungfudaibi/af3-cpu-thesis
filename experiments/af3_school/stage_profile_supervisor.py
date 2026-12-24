"""Launch the official diagnostic and enqueue two independent model reviews."""

import json
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parent
PROJECT = HOME.parent
sys.path.insert(0, str(PROJECT / "harness"))
import controller as base


def queue_reviews(report):
    if report["status"] != "complete" or len(report["runs"]) != 2:
        raise ValueError("Official profile is incomplete")
    for role, question in (
        ("compiler", "Compare optimized HLO hashes and marker counts. Explain what these can establish about execution. Recommend inspect-hlo or inspect-trace."),
        ("runtime", "Compare compile and synchronized runtime durations and the trace coverage. Explain what additional evidence is needed before attributing time to stages. Recommend inspect-hlo or inspect-trace."),
    ):
        request_id = f"af3-jax-stage-profile-{role}"
        path = base.HOME / "requests" / f"{request_id}.json"
        if not path.exists():
            base.write(path, {"id": request_id, "model": "deepseek", "role": role,
                              "stage": "official-stage-profile", "case": question,
                              "allowed_actions": ["inspect-hlo", "inspect-trace"],
                              "metrics": report})


def main():
    attempt = sys.argv[1] if len(sys.argv) == 2 else "1"
    if not attempt.isdecimal():
        raise ValueError("Expected a numeric attempt identifier")
    name = f"researcher-af3-1tce-jax-stage-profile-{attempt}"
    results = HOME / f"results-{attempt}"
    results.mkdir(exist_ok=True)
    receipt = results / "summary.json"
    if receipt.exists():
        queue_reviews(json.loads(receipt.read_text()))
        return
    mounts = (
        (PROJECT / "inputs", "/inputs"), (PROJECT / "models", "/models"),
        (PROJECT / "ccd", "/ccd"),
        (PROJECT / "followup/run_paired_1tce.py", "/experiment/run_paired_1tce.py"),
        (HOME / "run_v305_1tce.py", "/experiment/run_v305_1tce.py"),
        (HOME / "capture_official_profile.py", "/experiment/capture_official_profile.py"),
    )
    command = ["docker", "run", "--name", name, "--init", "--network=none",
               "--cpuset-cpus=0-9", "--cpuset-mems=0", "--memory=32g", "--memory-swap=32g",
               "--cap-drop=ALL", "--security-opt=no-new-privileges"]
    for source, target in mounts:
        command += ["--mount", f"type=bind,src={source},dst={target},readonly"]
    command += ["--mount", f"type=bind,src={results},dst=/results",
                "--entrypoint", "/opt/af3-venv/bin/python", base.IMAGE, "-u",
                "/experiment/capture_official_profile.py"]
    if any(state in {"running", "restarting", "paused"} for state in base.containers().values()):
        raise RuntimeError("Another AF3 benchmark is using the pinned CPU group")
    subprocess.run(command, check=True)
    queue_reviews(json.loads(receipt.read_text()))


if __name__ == "__main__":
    main()
