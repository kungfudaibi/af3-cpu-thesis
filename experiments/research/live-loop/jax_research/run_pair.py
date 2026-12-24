"""Run one fixed-shape staged JAX diagnostic and monolithic reference."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

from audit_outputs import audit
import run_v305_1tce as bench

RESULTS = Path("/results")
ENTRY = "/experiment/profile_entry.py"
CPU = list(range(10))
CASES = {
    "2jo9": ("37aa_2JO9.json", "8c1d06cf2108c818e785af5e84f2f0a8f46e660b03d5e366f4b292648246c3ce"),
    "1tce": ("107aa_1TCE.json", "5503fb206c126db2a9a23228e34c8ffd238a95f11ee1827b9701d81fded1e7e0"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--window-reference", type=Path,
                        help="Capture bounded whole-model traces and compare to this reference output root.")
    options = parser.parse_args()
    input_name, checksum = CASES[options.case]
    input_path = Path("/inputs") / input_name
    bench.INPUT, bench.JOB_NAME = input_path, input_path.stem
    state = {"status": "preflight", "input_sha256": checksum, "input": input_name,
             "cpus": CPU, "eigen": False, "samples": 5, "diffusion_steps": 200,
             "num_recycles": 10, "runs": {}}

    def save():
        temporary = RESULTS / ".summary.json"
        temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
        temporary.replace(RESULTS / "summary.json")

    try:
        if sorted(os.sched_getaffinity(0)) != CPU:
            raise ValueError("Unexpected CPU affinity")
        with input_path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != checksum:
                raise ValueError("Unexpected input hash")
        bench.prepare_runtime(state, save)
        subprocess.run([sys.executable, ENTRY, "--verify-source"], check=True, timeout=60)
        modes = ("baseline",) if options.window_reference else ("staged", "baseline")
        for mode in modes:
            state.update(status="waiting_resources", active_mode=mode)
            save()
            idle = bench.wait_for_idle(CPU)
            directory = RESULTS / mode
            directory.mkdir()
            output = directory / "output"
            environment = {**os.environ, "AF3_RESEARCH_MODE": mode,
                           "AF3_RESEARCH_ARTIFACTS": str(directory),
                           "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
                           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                           "MKL_NUM_THREADS": "1"}
            if options.window_reference:
                environment["AF3_RESEARCH_TRACE"] = "window"
                environment["XLA_FLAGS"] += " --xla_cpu_enable_xprof_traceme=true"
            args = [sys.executable, "-u", ENTRY, "--jax_backend=cpu", "--flash_attention_implementation=xla",
                    "--norun_data_pipeline", "--nocompress_large_output_files", "--num_recycles=10",
                    "--num_diffusion_samples=5", f"--json_path={input_path}", "--model_dir=/models",
                    f"--output_dir={output}"]
            state["status"] = "running"
            save()
            counters = resource.getrusage(resource.RUSAGE_CHILDREN)
            start = time.perf_counter()
            log_path = directory / "run.log"
            with log_path.open("x") as log:
                subprocess.run(args, env=environment, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=1800)
            elapsed = time.perf_counter() - start
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            log = log_path.read_text(errors="replace")
            phases = {name: float(seconds) for name, seconds in
                      re.findall(r"^AF3_RESEARCH (\S+) ([0-9.]+)$", log, re.M)}
            required = ("trunk", "diffusion", "confidence", "distogram") if mode == "staged" else ("full",)
            if not all(f"{name}.execute" in phases for name in required):
                raise ValueError("Missing synchronized stage timing")
            bench.parse_geometry(output / input_path.stem)
            state["runs"][mode] = {
                "wall_seconds": elapsed,
                "cpu_seconds": after.ru_utime + after.ru_stime - counters.ru_utime - counters.ru_stime,
                "timings_seconds": phases,
                "preflight_idle": idle,
                "hlo": dict(re.findall(r"^AF3_HLO (\S+) ([a-f0-9]{64})$", log, re.M)),
            }
            save()
        baseline = RESULTS / "baseline" / "output" / input_path.stem
        staged = RESULTS / "staged" / "output" / input_path.stem
        if options.window_reference:
            from analyze_windows import analyze
            reference = options.window_reference / input_path.stem
            state["comparison"] = {"strict": bench.compare(reference, baseline),
                                   "aligned": audit(reference, baseline)}
            state["windows"] = analyze(RESULTS / "baseline")
        else:
            state["comparison"] = {
                "strict": bench.compare(baseline, staged),
                "aligned": audit(baseline, staged),
                "staged_execute_sum_over_monolithic": sum(
                    value for key, value in state["runs"]["staged"]["timings_seconds"].items()
                    if key.endswith(".execute")
                ) / state["runs"]["baseline"]["timings_seconds"]["full.execute"],
            }
        state.update(status="complete", active_mode=None)
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
