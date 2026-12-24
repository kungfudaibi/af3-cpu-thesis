"""Run the seven missing AF3 cases serially and publish incremental diagnostics."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results" / "remaining-arm"
CGROUP = Path("/sys/fs/cgroup")
CPUS = "5-9,15-19"
CHUNK_ROWS = 128
ENV = {
    **os.environ,
    "PYTHONPATH": str(ROOT / "src" / "xfold"),
    "JAX_PLATFORMS": "cpu",
    "CUDA_VISIBLE_DEVICES": "-1",
    "HIP_VISIBLE_DEVICES": "-1",
    "OMP_NUM_THREADS": "10",
    "MKL_NUM_THREADS": "10",
    "OPENBLAS_NUM_THREADS": "10",
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_rss(pid):
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return 0, 0
    return tuple(int(re.search(rf"^{key}:\s+(\d+)", status, re.M)[1])
                 if re.search(rf"^{key}:\s+(\d+)", status, re.M) else 0
                 for key in ("VmRSS", "VmHWM"))


def memory_events():
    return dict((key, int(value)) for key, value in
                (row.split() for row in (CGROUP / "memory.events").read_text().splitlines()))


def await_input(case):
    path = ROOT / "processed" / f"{case['name']}.json"
    deadline = monotonic() + 45 * 60
    while not path.is_file():
        if monotonic() >= deadline:
            raise TimeoutError(path)
        sleep(10)
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != case["sha256"]:
            raise ValueError(f"Input hash mismatch: {path}")
    return path


def run_case(case, path, rows, output):
    output.mkdir()
    start = monotonic()
    begin = memory_events()
    args = [
        "taskset", "-c", CPUS, sys.executable, "-u",
        str(ASSETS / "profile_arm_suite_case.py"), "--chunk-rows", str(rows),
        "stages", str(output / "metrics"), f"--json_path={path}",
        f"--model_dir={ROOT / 'weights'}", "--norun_data_pipeline",
        f"--output_dir={output / 'structures'}", "--fastnn=false", "--num_diffusion_samples=5",
    ]
    peak_rss_kib = 0
    instance_peak_observed = 0
    with (output / "run.log").open("x") as log, (output / "memory.csv").open("x") as memory:
        memory.write("elapsed_seconds,process_rss_kib,process_hwm_kib,instance_current_bytes\n")
        with subprocess.Popen(args, env=ENV, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT) as worker:
            while worker.poll() is None:
                rss, hwm = read_rss(worker.pid)
                instance_bytes = int((CGROUP / "memory.current").read_text())
                peak_rss_kib = max(peak_rss_kib, hwm)
                instance_peak_observed = max(instance_peak_observed, instance_bytes)
                memory.write(f"{monotonic() - start:.3f},{rss},{hwm},{instance_bytes}\n")
                memory.flush()
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        code = worker.returncode
    finish = memory_events()
    report = {
        **case, "chunk_rows": rows, "exit_code": code, "wall_seconds": monotonic() - start,
        "observed_process_hwm_kib": peak_rss_kib,
        "observed_instance_peak_bytes": instance_peak_observed,
        "oom_kills": finish["oom_kill"] - begin["oom_kill"],
        "artifact_dir": output.name,
    }
    if code == 0:
        verification = subprocess.run(
            [sys.executable, str(ASSETS / "verify_output.py"), str(output / "structures")],
            env=ENV, cwd=ROOT, capture_output=True, text=True,
        )
        if verification.returncode == 0:
            (output / "verification.json").write_text(verification.stdout)
            stages = json.loads((output / "metrics" / "stage_times.json").read_text())
            totals = {key: value["total_s"] for key, value in stages.items()}
            stage_fractions = {
                key: totals[key] / totals["model"] for key in ("trunk", "diffusion", "confidence")
            }
            report.update(status="complete", stage_totals_seconds=totals,
                          model_stage_fractions=stage_fractions,
                          dominant_stage=max(stage_fractions, key=stage_fractions.get),
                          **json.loads((output / "metrics" / "elapsed.json").read_text()))
        else:
            report.update(status="output_check_failed", error=verification.stderr[-2000:])
    else:
        report["status"] = "oom" if report["oom_kills"] else "failed"
    write_json(output / "result.json", report)
    return report


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = RESULTS / "summary.json"
    inventory = json.loads((ASSETS / "asc25_input_inventory.json").read_text())
    cases = [
        {"name": item["name"], "residues": item["chains"][0]["length"], "sha256": item["sha256"]}
        for item in inventory["samples"] if item["chains"][0]["length"] > 436
        and item["name"] != "1284aa_4XWK"
    ]
    assert len(cases) == 7
    cases.sort(key=lambda item: item["residues"])
    summary = json.loads(report.read_text()) if report.exists() else {
        "cases": cases, "runs": [], "cpu_affinity": CPUS,
        "memory_max_bytes": int((CGROUP / "memory.max").read_text()),
    }
    summary["status"] = "checking_chunk_equivalence"
    write_json(report, summary)
    check = subprocess.check_output(
        ["taskset", "-c", CPUS, sys.executable, str(ASSETS / "profile_arm_suite_case.py"),
         "--check", "--chunk-rows", str(CHUNK_ROWS)], env=ENV, cwd=ROOT, text=True,
    )
    summary["chunk_check_max_abs_delta"] = json.loads(check.splitlines()[-1])
    for case in cases:
        name = case["name"]
        if any(run["name"] == name and run["status"] == "complete" for run in summary["runs"]):
            continue
        summary.update(status="waiting_input", active=name)
        write_json(report, summary)
        try:
            path = await_input(case)
        except (TimeoutError, ValueError) as error:
            summary["runs"].append({**case, "status": "input_unavailable", "error": str(error)})
            write_json(report, summary)
            continue
        rows = CHUNK_ROWS if case["residues"] >= 1200 else 0
        for candidate in (rows, CHUNK_ROWS if rows == 0 else 64):
            attempt = sum(run["name"] == name for run in summary["runs"]) + 1
            directory = RESULTS / f"{name}-attempt-{attempt:02d}"
            while directory.exists():
                attempt += 1
                directory = RESULTS / f"{name}-attempt-{attempt:02d}"
            summary.update(status="running", active=name, active_dir=directory.name, chunk_rows=candidate)
            write_json(report, summary)
            run = run_case(case, path, candidate, directory)
            summary["runs"].append(run)
            write_json(report, summary)
            if run["status"] != "oom":
                break
    completed = {run["name"] for run in summary["runs"] if run["status"] == "complete"}
    summary.update(status="complete" if len(completed) == len(cases) else "complete_with_failures")
    summary.pop("active", None)
    summary.pop("active_dir", None)
    write_json(report, summary)


if __name__ == "__main__":
    main()
