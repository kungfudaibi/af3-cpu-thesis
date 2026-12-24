"""Compare the Tokamax fallback and xfold CPU-style SwiGLU on synthetic tensors."""

import json
import os
from pathlib import Path
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import tokamax

from run_v305_1tce import wait_for_idle


TOKEN_SHAPE = (5, 128, 768)
WEIGHT_SHAPE = (768, 2, 1536)
CPUS = list(range(10))


def tokamax_default(x, weights):
    return jax.vmap(lambda sample: tokamax.gated_linear_unit(
        sample, weights, activation=jax.nn.swish
    ))(x)


def packed_matmul(x, weights):
    hidden = weights.shape[-1]
    projected = x @ weights.reshape(weights.shape[0], 2 * hidden)
    gate, value = jnp.split(projected, 2, axis=-1)
    return jax.nn.silu(gate) * value


def measure(executable, args, iterations):
    start = time.perf_counter()
    for _ in range(iterations):
        jax.block_until_ready(executable(*args))
    return (time.perf_counter() - start) * 1000 / iterations


def main():
    directory = Path(sys.argv[1])
    if sorted(os.sched_getaffinity(0)) != CPUS or jax.default_backend() != "cpu":
        raise ValueError("Expected CPU backend and affinity 0-9")
    idle = wait_for_idle(CPUS)
    rng = np.random.default_rng(20261122)
    x = rng.standard_normal(TOKEN_SHAPE, dtype=np.float32)
    weights = rng.standard_normal(WEIGHT_SHAPE, dtype=np.float32) / np.float32(np.sqrt(768))
    args = jax.block_until_ready(jax.device_put((x, weights)))
    implementations = {"tokamax_default": tokamax_default, "packed_matmul": packed_matmul}
    summary = {"status": "running", "seed": 20261122, "jax": jax.__version__, "x": TOKEN_SHAPE,
               "weights": WEIGHT_SHAPE, "dtype": "float32", "cpus": CPUS,
               "xla_flags": os.environ["XLA_FLAGS"], "preflight_idle": idle, "arms": {}}
    summary_path = directory / "summary.json"

    def write_summary():
        temporary = directory / ".summary.json"
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        temporary.replace(summary_path)

    try:
        write_summary()
        executables = {}
        outputs = {}
        for name, function in implementations.items():
            start = time.perf_counter()
            lowered = jax.jit(function).lower(*args)
            lower_s = time.perf_counter() - start
            start = time.perf_counter()
            executable = lowered.compile()
            compile_s = time.perf_counter() - start
            (directory / f"{name}.optimized-hlo.txt").write_text(executable.as_text())
            summary["arms"][name] = {"lower_seconds": lower_s, "compile_seconds": compile_s,
                                     "block_milliseconds": []}
            outputs[name] = np.asarray(jax.block_until_ready(executable(*args)))
            executables[name] = executable

        reference, candidate = outputs.values()
        np.testing.assert_allclose(candidate, reference, rtol=1e-5, atol=1e-6)
        summary["correctness"] = {"exact": bool(np.array_equal(candidate, reference)),
                                  "max_abs_delta": float(np.max(np.abs(candidate - reference)))}
        for executable in executables.values():
            measure(executable, args, 5)
        names = tuple(executables)
        summary.update(warmups_per_arm=5, pairs=16, iterations_per_block=12)
        elapsed_by_arm = {name: summary["arms"][name]["block_milliseconds"] for name in names}
        for pair in range(summary["pairs"]):
            order = names if pair % 2 == 0 else names[::-1]
            for name in order:
                elapsed_by_arm[name].append(measure(executables[name], args, summary["iterations_per_block"]))
        for arm in summary["arms"].values():
            arm["median_milliseconds"] = statistics.median(arm["block_milliseconds"])
        summary["paired_candidate_over_baseline"] = statistics.median(
            candidate_ms / reference_ms
            for reference_ms, candidate_ms in zip(*elapsed_by_arm.values(), strict=True)
        )
        summary["status"] = "complete"
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        write_summary()


if __name__ == "__main__":
    main()
