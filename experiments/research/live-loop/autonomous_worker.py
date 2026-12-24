"""Execute one budgeted AF3 A/B batch inside the pinned CPU image."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import run_v305_1tce as bench
import run_paired_1tce as paired

ROOT = Path("/results")
SHARED = Path("/autonomy")
PRIOR = Path("/prior")
CASES = {
    "1tce": ("107aa_1TCE.json", "5503fb206c126db2a9a23228e34c8ffd238a95f11ee1827b9701d81fded1e7e0"),
    "2jo9": ("37aa_2JO9.json", "8c1d06cf2108c818e785af5e84f2f0a8f46e660b03d5e366f4b292648246c3ce"),
}
MODES = {
    "thread-profile": ("1tce", 10, True),
    "compile-check": ("1tce", 10, False),
    "core-scaling": ("1tce", 5, True),
    "second-input": ("2jo9", 10, False),
}


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def profile(wrapper):
    try:
        child = (Path("/proc") / str(wrapper) / f"task/{wrapper}/children").read_text().split()[0]
        threads = list((Path("/proc") / child / "task").iterdir())
    except (OSError, IndexError):
        return {}
    result = {}
    for thread in threads:
        try:
            run, delay, _ = map(int, (thread / "schedstat").read_text().split())
        except (OSError, ValueError):
            continue
        result[thread.name] = (run, delay)
    return result


def trial(mode, name, eigen, cores, warm):
    folder = ROOT / "trials" / name
    folder.mkdir(parents=True, exist_ok=True)
    accepted = folder / "accepted.json"
    if accepted.is_file():
        return json.loads(accepted.read_text())
    for attempt in sorted(folder.glob("attempt-*"), reverse=True):
        receipt = attempt / "receipt.json"
        if receipt.is_file():
            data = json.loads(receipt.read_text())
            save(accepted, data)
            return data
        if (attempt / "metrics.json").is_file():
            bench.parse_geometry(attempt / "output" / bench.JOB_NAME)
            data = json.loads((attempt / "metrics.json").read_text())
            compile_dir = folder / f"compile-{attempt.name}"
            hlo = [{"name": file.name, "sha256": digest(file)}
                   for file in sorted(compile_dir.glob("*after_optimizations.txt"))]
            data.update(eigen=eigen, cores=cores, cache_state="warm" if warm else "cold",
                        attempt=str(attempt.relative_to(ROOT)), profile={}, optimized_hlo=hlo,
                        recovered_without_profile=True)
            save(accepted, data)
            return data
    charges = SHARED / "charges"
    attempt_id = len(list(charges.glob(f"{mode}-{name}-*.charge"))) + 1
    attempt = folder / f"attempt-{attempt_id:02d}"
    cache = folder / f"cache-{attempt_id:02d}"
    if warm and not cache.exists():
        template = PRIOR / "cache" / f"c{cores}-eigen-{str(eigen).lower()}"
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            scratch = Path(staging) / "cache"
            shutil.copytree(template, scratch)
            scratch.rename(cache)
    cache_entries = bench.count_cache(cache)
    if bool(cache_entries) != warm:
        raise RuntimeError("Compilation cache precondition failed")
    resources = bench.wait_for_idle(list(range(10)))
    if len(list(charges.glob("*.charge"))) >= 12:
        raise RuntimeError("Inference budget exhausted")
    # Consume budget before launching. A crash can overcount an attempt, never undercount it.
    (charges / f"{mode}-{name}-{attempt_id:02d}.charge").touch(exist_ok=False)
    command = [sys.executable, __file__, "--trial", mode, str(attempt),
               str(cores), str(eigen), str(cache)]
    samples = {}
    observations = 0
    with subprocess.Popen(command) as process:
        while process.poll() is None:
            sample = profile(process.pid)
            if sample:
                observations += 1
                samples.update(sample)
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    data = json.loads((attempt / "metrics.json").read_text())
    compile_dir = folder / f"compile-{attempt.name}"
    hlo = [{"name": file.name, "sha256": digest(file)}
           for file in sorted(compile_dir.glob("*after_optimizations.txt"))]
    data.update(eigen=eigen, cores=cores, cache_state="warm" if warm else "cold",
                attempt=str(attempt.relative_to(ROOT)), resources=resources,
                cache_files_before=cache_entries, optimized_hlo=hlo,
                profile={"snapshots": observations, "observed_threads": len(samples),
                         "sampled_cpu_seconds": sum(row[0] for row in samples.values()) / 1e9,
                         "sampled_runqueue_seconds": sum(row[1] for row in samples.values()) / 1e9,
                         "threads_over_0_1_cpu_seconds": sum(row[0] >= 1e8 for row in samples.values())})
    save(attempt / "receipt.json", data)
    save(accepted, data)
    return data


def main():
    mode = sys.argv[2] if sys.argv[1] == "--trial" else sys.argv[1]
    case, cores, warm = MODES[mode]
    filename, checksum = CASES[case]
    bench.INPUT = Path("/inputs") / filename
    bench.JOB_NAME = bench.INPUT.stem
    if sys.argv[1] == "--trial":
        _, _, _, output, count, eigen, cache = sys.argv
        directory = Path(output)
        dump = directory.parent / f"compile-{directory.name}"
        flags = (f"--xla_dump_to={dump}", "--xla_dump_hlo_as_text",
                 "--xla_dump_hlo_module_re=jit_forward_fn", "--xla_dump_max_hlo_modules=3") if mode == "compile-check" else ()
        bench.run_trial(directory, list(range(int(count))), eigen == "True",
                        Path(cache), "", xla_flags=flags, timeout=1800)
        return
    state = {"status": "starting", "mode": mode, "input_sha256": checksum,
             "assigned_cpus": list(range(cores)), "runs": [], "pairs": [], "pairs_geometry": {}}

    def persist():
        save(ROOT / "summary.json", state)

    try:
        if sorted(os.sched_getaffinity(0)) != list(range(10)) or digest(bench.INPUT) != checksum:
            raise ValueError("CPU affinity or input checksum mismatch")
        bench.prepare_runtime(state, persist)
        for index in (1, 2):
            order = (True, False) if index == 1 else (False, True)
            group = {}
            for eigen in order:
                name = f"pair-{index:02d}-eigen-{str(eigen).lower()}"
                state.update(status="running", active_run=name)
                persist()
                data = trial(mode, name, eigen, cores, warm)
                data["pair"] = index
                state["runs"].append(data)
                group[eigen] = ROOT / data["attempt"] / "output" / bench.JOB_NAME
                persist()
            state["pairs_geometry"][index] = paired.audit(group[True], group[False])
            state["pairs"] = paired.summarize(state["runs"])
            persist()
        state.update(status="complete", active_run=None)
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        persist()


if __name__ == "__main__":
    main()
