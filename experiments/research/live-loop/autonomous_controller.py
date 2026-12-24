"""Resume a bounded AF3 CPU research loop on the existing BW1100 host."""

import hashlib
import json
from pathlib import Path
import sys
import time

HOME = Path(__file__).resolve().parent
PROJECT = HOME.parent
sys.path.insert(0, str(PROJECT / "harness"))
import controller as base

STATE = HOME / "state.json"
CHOICES = ("compile-check", "core-scaling")
CASES = ("thread-profile", *CHOICES, "second-input")
REVIEW_WAIT = 600


def append(state, mode):
    if len(state["jobs"]) >= 3 or mode not in CASES:
        raise ValueError("Research plan outside the pilot budget")
    key = hashlib.sha256(f"af3-v305-cpu-20261122:{mode}".encode()).hexdigest()[:10]
    state["jobs"].append({"mode": mode, "id": key, "state": "pending", "launches": 0,
                          "container": f"{base.PREFIX}research-{key}"})


def choose(reviews, deadline, now):
    choices = [item.get("recommendation") for item in reviews]
    if len(choices) == 2 and all(choice in CHOICES for choice in choices):
        if choices[0] == choices[1]:
            return choices[0], "subagents-agreed"
        return "compile-check", "subagents-disagreed"
    if now >= deadline:
        if any(choice in CHOICES for choice in choices):
            return next(choice for choice in choices if choice in CHOICES), "one-subagent"
        return "compile-check", "model-timeout"
    return None


def request(job, result):
    details = base.pack(result)
    details["profiles"] = [
        dict(eigen=run["eigen"], pair=run["pair"], profile=run.get("profile", {}),
             optimized_hlo=run.get("optimized_hlo", []))
        for run in result["runs"]
    ]
    for specialist, prompt in (
        ("compiler", "Analyze plausible XLA execution-path differences. Choose compile-check for a cold HLO diagnostic or core-scaling for a fixed-settings 5-core comparison. State what evidence distinguishes the hypotheses."),
        ("scheduler", "Analyze sampled per-thread CPU usage and runqueue delay. State if delay counters appear unavailable. Choose compile-check or core-scaling based on which measurement discriminates the hypotheses."),
    ):
        name = f"af3-loop-{job['id']}-{specialist}"
        path = base.HOME / "requests" / f"{name}.json"
        if not path.exists():
            base.write(path, {"id": name, "model": "deepseek", "role": specialist,
                              "stage": job["mode"], "case": prompt,
                              "allowed_actions": list(CHOICES), "metrics": details})


def review_receipts(job):
    return [base.read(base.HOME / "responses" / f"af3-loop-{job['id']}-{role}.json", {})
            for role in ("compiler", "scheduler")]


def launch(job, folder):
    folder.mkdir(parents=True, exist_ok=True)
    inputs = [(base.PRIOR, "/prior"), (PROJECT / "inputs", "/inputs"),
              (PROJECT / "models", "/models"), (PROJECT / "ccd", "/ccd"),
              (HOME / "run_v305_1tce.py", "/experiment/run_v305_1tce.py"),
              (PROJECT / "followup/run_paired_1tce.py", "/experiment/run_paired_1tce.py"),
              (HOME / "autonomous_worker.py", "/experiment/autonomous_worker.py")]
    args = ["run", "-d", "--name", job["container"], "--init", "--network=none",
            "--cpuset-cpus=0-9", "--cpuset-mems=0", "--memory=32g", "--memory-swap=32g",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--label", "af3.research=true"]
    for source, target in inputs:
        args.extend(["--mount", f"type=bind,src={source},dst={target},readonly"])
    args.extend(["--mount", f"type=bind,src={folder},dst=/results",
                 "--mount", f"type=bind,src={HOME / 'charges'},dst=/autonomy/charges",
                 "--entrypoint", "/opt/af3-venv/bin/python", base.IMAGE, "-u",
                 "/experiment/autonomous_worker.py", job["mode"]])
    base.docker(*args)


def tick(state):
    if state.get("finished_at") or (HOME / "paused").exists():
        return
    if not state["jobs"]:
        append(state, "thread-profile")
    job = state["jobs"][-1]
    folder = HOME / "jobs" / job["id"]
    result = base.read(folder / "summary.json", {})
    job.update(accepted=len(result.get("runs", [])), active=result.get("active_run"),
               worker_status=result.get("status"))
    active = base.containers()
    live = {"running", "restarting", "paused"}
    used = len(list((HOME / "charges").glob("*.charge")))
    state["attempts_used"] = used
    if active.get(job["container"]) in live:
        job["state"] = "running"
        return
    if result.get("status") == "complete" and len(result["runs"]) == 4 and len(result["pairs"]) == 2:
        if job["mode"] == "thread-profile":
            job.setdefault("review_deadline", time.time() + REVIEW_WAIT)
            request(job, result)
            decision = choose(review_receipts(job), job["review_deadline"], time.time())
            if decision is None:
                job["state"] = "reviewing"
                return
            mode, job["decision_reason"] = decision
            job["state"] = "complete"
            append(state, mode)
            return
        job["state"] = "complete"
        if job["mode"] in CHOICES and used + 4 <= 12 and (PROJECT / "inputs/37aa_2JO9.json").is_file():
            append(state, "second-input")
            return
        reason = "pilot-finished" if job["mode"] == "second-input" else "no-second-input-or-budget"
    elif used >= 12 or job["launches"] >= 2:
        job["state"] = "failed"
        job["error"] = result.get("error") or "Attempt limit reached"
        reason = "trial-incomplete"
        if job["mode"] in CHOICES and used + 4 <= 12 and (PROJECT / "inputs/37aa_2JO9.json").is_file():
            append(state, "second-input")
            return
    elif any(status in live for status in active.values()):
        job["state"] = "waiting-for-other-container"
        return
    else:
        # A lost Docker acknowledgement is reconciled by the stable name on the next tick.
        job.update(state="launching", launches=job["launches"] + 1)
        base.write(STATE, state)
        if job["container"] in active:
            base.docker("start", job["container"])
        else:
            launch(job, folder)
        job["state"] = "running"
        return
    state.update(finished_at=base.stamp(), reason=reason)


def publish(state):
    snapshot = {**state, "heartbeat": base.stamp(), "paused": (HOME / "paused").exists()}
    base.write(HOME / "status.json", snapshot)
    archived = []
    for job in state["jobs"]:
        if job["state"] not in {"complete", "failed"}:
            continue
        data = base.read(HOME / "jobs" / job["id"] / "summary.json", {})
        rows = [{field: run[field] for field in
                 ("pair", "eigen", "cores", "cache_state", "wall_seconds", "model_seconds",
                  "cpu_seconds", "peak_rss_kib", "profile", "optimized_hlo") if field in run}
                for run in data.get("runs", [])]
        archived.append({"task": job["mode"], "id": job["id"], "state": job["state"],
                         "input_sha256": data.get("input_sha256"),
                         "decision_reason": job.get("decision_reason"), "runs": rows,
                         "pairs": data.get("pairs", []), "pairs_geometry": data.get("pairs_geometry", {})})
    if archived:
        base.write(HOME / "publication.json", {"version": "3.0.5", "jobs": archived,
                                               "finished_at": state.get("finished_at")})


def daemon():
    import fcntl

    (HOME / "charges").mkdir(exist_ok=True)
    with (HOME / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = base.read(STATE, {"budget": 12, "attempts_used": 0, "jobs": []})
        while True:
            try:
                tick(state)
                state.pop("last_error", None)
            except Exception as exc:
                state["last_error"] = str(exc)[:300]
                print(f"{base.stamp()} {exc}", flush=True)
            base.write(STATE, state)
            publish(state)
            if state.get("finished_at"):
                break
            time.sleep(15)


if __name__ == "__main__":
    daemon()
