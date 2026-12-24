"""Run a resource-aware, matched-core xfold benchmark on the school s2 node."""

import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import time


ROOT = Path.home() / "bishe"
HERE = Path(__file__).resolve().parent
INPUT = ROOT / "inputs/asc25_candidate/processed/107aa_1TCE.json"
INPUT_SHA256 = "5503fb206c126db2a9a23228e34c8ffd238a95f11ee1827b9701d81fded1e7e0"
SERIAL = "xfold-cpu-recycle11-noise-streams"
PARALLEL = f"{SERIAL}-parallel5"
GIB = 1024**3


def physical_cpus():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(siblings.read_text().strip(), cpu)
    return tuple(cores.values())


def cpu_ticks(cpus):
    siblings = set()
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        for item in path.read_text().strip().split(","):
            first, *last = map(int, item.split("-"))
            siblings.update(range(first, (last or [first])[0] + 1))
    counters = {f"cpu{cpu}": None for cpu in siblings}
    with open("/proc/stat") as handle:
        for line in handle:
            name, *fields = line.split()
            if name in counters:
                ticks = list(map(int, fields[:8]))
                counters[name] = (ticks[3], sum(ticks))
    return [value for value in counters.values() if value is not None]


def wait_for_resources(cpus, deadline):
    while time.monotonic() < deadline:
        before = cpu_ticks(cpus)
        time.sleep(5)
        after = cpu_ticks(cpus)
        idle = [
            (idle_end - idle_start) / max(1, total_end - total_start)
            for (idle_start, total_start), (idle_end, total_end) in zip(before, after, strict=True)
        ]
        memory = re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)
        memory_gib = int(memory[1]) * 1024 / GIB
        disk = os.statvfs(ROOT)
        disk_gib = disk.f_bavail * disk.f_frsize / GIB
        snapshot = {"least_idle_cpu_fraction": min(idle), "memory_gib": memory_gib,
                    "output_free_gib": disk_gib, "load_1m": os.getloadavg()[0]}
        if disk_gib < 8:
            raise RuntimeError(f"Output filesystem below 8 GiB free: {snapshot}")
        if memory_gib >= 20 and min(idle) >= 0.6:
            return snapshot
        print(f"Waiting for resources: {snapshot}", flush=True)
        time.sleep(60)
    raise TimeoutError("Resource window expired before the next run")


def run_trial(name, variant, threads, cpus, deadline):
    resources = wait_for_resources(cpus, deadline)
    print(f"{datetime.now().astimezone().isoformat()} START {name} {resources}", flush=True)
    subprocess.run([
        "taskset", "-c", ",".join(map(str, cpus)),
        sys.executable, str(HERE / "run_xfold_cpu.py"),
        "--input", str(INPUT), "--name", name, "--variant", variant,
        "--threads", str(threads), "--timeout", "1800",
    ], check=True)
    log = (ROOT / "logs" / f"{name}.log").read_text()
    model_time = re.search(r"Running model inference for seed 1 took\s+([\d.]+) seconds", log)
    if not model_time:
        raise RuntimeError(f"Model timing missing: {name}")
    metrics = json.loads((ROOT / "logs" / f"{name}.json").read_text())
    output = ROOT / "outputs" / name / "107aa_1tce"
    subprocess.run([sys.executable, str(HERE / "verify_smoke.py"), str(output)], check=True)
    return {"name": name, "resources": resources, "model_seconds": float(model_time[1]), **metrics}


def compare_samples(serial, parallel):
    from alphafold3.cpp import cif_dict

    first, second = [ROOT / "outputs" / run["name"] / "107aa_1tce" for run in (serial, parallel)]
    differences = {}
    maximum = 0.0
    for sample in range(5):
        relative_path = f"seed-1_sample-{sample}/model.cif"
        left, right = [cif_dict.from_string((path / relative_path).read_text()) for path in (first, second)]
        left_keys, right_keys = set(left), set(right)
        differences[sample] = sorted(
            key for key in left_keys | right_keys
            if key != "_ma_model_list.model_group_name"
            and (key not in left_keys or key not in right_keys or left[key] != right[key])
        )
        for key in ("Cartn_x", "Cartn_y", "Cartn_z"):
            field = f"_atom_site.{key}"
            deltas = (abs(float(a) - float(b)) for a, b in zip(left[field], right[field], strict=True))
            maximum = max(maximum, max(deltas))

    rankings = []
    for output in (first, second):
        with (output / "ranking_scores.csv").open(newline="") as handle:
            scores = {int(row["sample"]): float(row["ranking_score"]) for row in csv.DictReader(handle)}
        if set(scores) != set(range(5)) or not all(map(math.isfinite, scores.values())):
            raise RuntimeError(f"Invalid ranking indices or values: {output}")
        rankings.append(scores)
    return {"max_coordinate_delta_angstrom": maximum, "differing_cif_fields": differences,
            "ranking_scores_identical": rankings[0] == rankings[1]}


def write_state(path, state):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(state, indent=2) + "\n")
    pending.replace(path)


def main():
    if os.uname().nodename.split(".")[0] != "cpu-host":
        raise SystemExit("This benchmark is configured for cpu-host (s2)")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    if sys.argv[1:] == ["--detach"]:
        launch_background(logs)
        return
    if sys.argv[1:]:
        raise SystemExit("Usage: run_1tce_benchmark.py [--detach]")
    with (logs / "1tce_benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A 1TCE benchmark is already active") from None
        signal.signal(signal.SIGTERM, stop)
        benchmark(logs)


def launch_background(logs):
    log = logs / f"1tce_benchmark_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.controller.log"
    with log.open("x") as handle:
        child = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve())], start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
        )
    try:
        code = child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        print(f"PID {child.pid}\nController log {log}")
    else:
        raise SystemExit(f"Benchmark exited immediately ({code})\n{log.read_text()}")


def stop(_number, _frame):
    raise RuntimeError("Stopped by SIGTERM")


def benchmark(logs):
    prefix = f"1tce_benchmark_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    report = logs / f"{prefix}.summary.json"
    state = {"status": "running", "input": str(INPUT), "input_sha256": INPUT_SHA256,
             "pairs": [], "results_by_core_budget": {}}
    print(f"Summary: {report}", flush=True)
    deadline = time.monotonic() + 24 * 3600
    try:
        write_state(report, state)
        if hashlib.sha256(INPUT.read_bytes()).hexdigest() != INPUT_SHA256:
            raise RuntimeError("Input checksum differs from the recorded 1TCE benchmark")
        cpus = physical_cpus()
        if len(cpus) < 10:
            raise RuntimeError("The runner needs access to 10 physical cores for its largest comparison")
        state["source_sha256"] = {
            variant: {file: hashlib.sha256((ROOT / variant / file).read_bytes()).hexdigest()
                      for file in ("run_alphafold.py", "xfold/alphafold3.py", "xfold/nn/diffusion_head.py")}
            for variant in (SERIAL, PARALLEL)
        }
        for cores in (5, 10):
            selected = cpus[:cores]
            group = []
            for repeat in range(1, 4):
                modes = [("serial", SERIAL, cores), ("parallel", PARALLEL, cores // 5)]
                if repeat == 2:
                    modes.reverse()
                runs = {}
                for mode, variant, threads in modes:
                    name = f"{prefix}_c{cores}_r{repeat}_{mode}"
                    runs[mode] = run_trial(name, variant, threads, selected, deadline)
                    state["last_completed_run"] = runs[mode]
                    write_state(report, state)
                comparison = compare_samples(runs["serial"], runs["parallel"])
                pair = {"cores": cores, "cpu_ids": selected, "repeat": repeat, **runs, "comparison": comparison}
                group.append(pair)
                state["pairs"].append(pair)
                write_state(report, state)
            state["results_by_core_budget"][cores] = summarize(group)
            write_state(report, state)
        state["status"] = "complete"
    except Exception as error:
        state.update(status="stopped", error=str(error))
        raise
    finally:
        write_state(report, state)


def summarize(pairs):
    return {
        "runs_per_mode": len(pairs),
        "paired_model_speedup_median": median(
            pair["serial"]["model_seconds"] / pair["parallel"]["model_seconds"] for pair in pairs
        ),
        "all_pairs_match": all(
            pair["comparison"]["ranking_scores_identical"] and not any(pair["comparison"]["differing_cif_fields"].values())
            for pair in pairs
        ),
        **{
            mode: {key: median(pair[mode][key] for pair in pairs)
                   for key in ("model_seconds", "wall_seconds", "peak_rss_kib", "user_seconds", "system_seconds")}
            for mode in ("serial", "parallel")
        },
    }


if __name__ == "__main__":
    main()
