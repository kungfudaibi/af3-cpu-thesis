"""Capture synchronized JAX CPU traces and optimized HLO in an isolated AF3 container."""

import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import run_v305_1tce as bench
import run_paired_1tce as paired

RESULTS = Path("/results")
PHASES = ("af3_trunk", "af3_diffusion", "af3_confidence", "af3_distogram")


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def dump_flags(folder):
    return (f"--xla_dump_to={folder / 'hlo'}", "--xla_dump_hlo_as_text",
            "--xla_dump_hlo_module_re=^jit_apply_fn$",
            "--xla_cpu_enable_xprof_traceme=true")


def trace_options(jax):
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    return options


def smoke(folder):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def apply_fn(a, b):
        with jax.named_scope("af3_smoke_matmul"):
            return a @ b

    a = jnp.ones((128, 128))
    fn = apply_fn.lower(a, a).compile()
    hlo = folder / "hlo"
    hlo.mkdir(exist_ok=True)
    (hlo / "jit_apply_fn.compiled_after_optimizations.txt").write_text(fn.as_text())
    with jax.profiler.trace(str(folder / "trace"), profiler_options=trace_options(jax)):
        with jax.profiler.TraceAnnotation("af3_cpu_execute"):
            jax.block_until_ready(fn(a, a))
    validate_capture(folder, ("af3_smoke_matmul",))


def wrap(source, begin, end, label):
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError(f"Official source anchor changed for {label}")
    start = source.index(begin)
    stop = source.index(end, start)
    block = source[start:stop]
    body = "".join(("  " + line) if line.strip() else line
                   for line in block.splitlines(keepends=True))
    return source[:start] + f'    with jax.named_scope("{label}"):\n' + body + source[stop:]


def instrument():
    from alphafold3.model import model

    model_source = Path(model.__file__)
    source = model_source.read_text()
    sections = (
        ("    if hk.running_init():\n      embeddings,", "    samples = self._sample_diffusion(", "af3_trunk"),
        ("    samples = self._sample_diffusion(", "    # Compute dist_error_fn", "af3_diffusion"),
        ("    confidence_output = mapping.sharded_map(", "    distogram = distogram_head.DistogramHead(", "af3_confidence"),
        ("    distogram = distogram_head.DistogramHead(", "    output = {\n        'diffusion_samples'", "af3_distogram"),
    )
    # Build from the end so that downstream anchors retain their original indentation.
    for start, end, label in reversed(sections):
        # Match the next outer scope if the adjacent section has already been wrapped.
        if label == "af3_confidence":
            end = '    with jax.named_scope("af3_distogram"):'
        elif label == "af3_trunk":
            end = '    with jax.named_scope("af3_diffusion"):'
        source = wrap(source, start, end, label)
    compile(source, str(model_source), "exec")
    model_source.write_text(source)

    entry = Path(bench.SOURCE)
    original = "    result = self._model(rng_key, featurised_example)\n"
    replacement = '''    profile_dir = os.environ["AF3_TRACE_DIR"]
    runner = self._model
    args = (*runner.args, rng_key, featurised_example)
    compile_start = time.perf_counter()
    compiled = runner.func.lower(*args).compile()
    print(f"AF3_PROFILE_COMPILE_SECONDS {time.perf_counter() - compile_start:.6f}", flush=True)
    dump_dir = os.path.join(os.path.dirname(profile_dir), "hlo")
    os.makedirs(dump_dir, exist_ok=True)
    with open(os.path.join(dump_dir, "jit_apply_fn.compiled_after_optimizations.txt"), "w") as handle:
      handle.write(compiled.as_text())
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    with jax.profiler.trace(profile_dir, profiler_options=options):
      with jax.profiler.TraceAnnotation("af3_cpu_execute"):
        execute_start = time.perf_counter()
        result = jax.block_until_ready(compiled(*args))
        print(f"AF3_PROFILE_EXECUTE_SECONDS {time.perf_counter() - execute_start:.6f}", flush=True)
'''
    source = entry.read_text()
    if source.count(original) != 1:
        raise ValueError("Official inference anchor changed")
    source = source.replace(original, replacement)
    compile(source, str(entry), "exec")
    entry.write_text(source)


def validate_capture(folder, scopes):
    files = sorted((folder / "hlo").rglob("*after_optimizations.txt"))
    if not files or not all("jit_apply_fn" in path.name for path in files):
        raise ValueError("Missing optimized HLO for jit_apply_fn")
    phase_counts = {scope: 0 for scope in scopes}
    for path in files:
        text = path.read_text()
        for scope in scopes:
            phase_counts[scope] += text.count(scope)
    if not all(phase_counts.values()):
        raise ValueError(f"Missing phase name in optimized HLO: {phase_counts}")
    traces = sorted((folder / "trace").rglob("*.xplane.pb"))
    if not any(path.stat().st_size for path in traces):
        raise ValueError("Missing XProf runtime trace")
    trace_json = sorted((folder / "trace").rglob("*.trace.json.gz"))
    if not trace_json:
        raise ValueError("Missing trace JSON for runtime marker check")
    # Avoid materializing long traces in memory.
    seen = {scope: False for scope in ("af3_cpu_execute", *scopes)}
    for path in trace_json:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            chunk = ""
            while block := handle.read(1024 * 1024):
                window = chunk + block
                for name in seen:
                    seen[name] |= name in window
                chunk = window[-128:]
    if not seen["af3_cpu_execute"]:
        raise ValueError("Runtime trace lacks the synchronized execution marker")
    return {
        "hlo": [{"file": str(path.relative_to(folder)), "bytes": path.stat().st_size,
                 "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()}
                for path in files],
        "hlo_phase_mentions": phase_counts,
        "trace_markers": seen,
        "trace_files": [{"file": str(path.relative_to(folder)), "bytes": path.stat().st_size}
                        for path in (*traces, *trace_json)],
    }


def collect(folder, eigen):
    cache = folder / "cache"
    if bench.count_cache(cache):
        raise ValueError("Diagnostic compilation cache must start empty")
    os.environ["AF3_TRACE_DIR"] = str(folder / "trace")
    bench.run_trial(folder / "trial", list(range(10)), eigen, cache, "",
                    xla_flags=dump_flags(folder), timeout=1800)
    evidence = validate_capture(folder, PHASES)
    log = (folder / "trial/run.log").read_text()
    for key in ("compile", "execute"):
        match = re.search(rf"^AF3_PROFILE_{key.upper()}_SECONDS ([0-9.]+)$", log, re.M)
        if not match:
            raise ValueError(f"Missing {key} duration marker")
        evidence[f"diagnostic_{key}_seconds"] = float(match[1])
    evidence["eigen"] = eigen
    write(folder / "capture.json", evidence)
    return evidence


def main():
    state = {"status": "starting", "jitted_module": "jit_apply_fn", "runs": []}

    def persist():
        write(RESULTS / "summary.json", state)

    try:
        if sorted(os.sched_getaffinity(0)) != list(range(10)):
            raise ValueError("Expected fixed CPU affinity 0–9")
        smoke_dir = RESULTS / "smoke"
        smoke_dir.mkdir(exist_ok=True)
        env = {**os.environ, "XLA_FLAGS": " ".join(dump_flags(smoke_dir))}
        state["status"] = "smoke"
        persist()
        subprocess.run([sys.executable, __file__, "--smoke", str(smoke_dir)],
                       env=env, timeout=120, check=True)
        state["smoke"] = validate_capture(smoke_dir, ("af3_smoke_matmul",))
        bench.prepare_runtime(state, persist)
        instrument()
        for eigen in (True, False):
            folder = RESULTS / f"eigen-{str(eigen).lower()}"
            folder.mkdir(exist_ok=True)
            state.update(status="waiting_resources", active_eigen=eigen)
            persist()
            bench.wait_for_idle(list(range(10)))
            state["status"] = "running"
            persist()
            subprocess.run([sys.executable, __file__, "--capture", str(folder), str(eigen)], check=True)
            state["runs"].append(json.loads((folder / "capture.json").read_text()))
            persist()
        truth = RESULTS / "eigen-true/trial/output" / bench.JOB_NAME
        candidate = RESULTS / "eigen-false/trial/output" / bench.JOB_NAME
        state["geometry"] = paired.audit(truth, candidate)
        state.update(status="complete", active_eigen=None)
    except Exception as error:
        state.update(status="failed", error=str(error))
        raise
    finally:
        persist()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--smoke"]:
        smoke(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["--capture"]:
        collect(Path(sys.argv[2]), sys.argv[3] == "True")
    else:
        main()
