"""Collect short XProf windows within one execution, with host timestamps."""

import threading
import time

import jax


def run(executable, arguments, directory):
    windows = (("mid", 95, 4), ("late", 160, 4))
    completed = threading.Event()
    failures = []
    start = time.perf_counter()

    def capture():
        try:
            options = jax.profiler.ProfileOptions()
            options.python_tracer_level = 0
            options.host_tracer_level = 1
            for name, offset, duration in windows:
                if completed.wait(max(0, start + offset - time.perf_counter())):
                    break
                with jax.profiler.trace(str(directory / ("trace-" + name)), profiler_options=options):
                    stamp = time.perf_counter() - start
                    with jax.profiler.TraceAnnotation("AF3_WINDOW_" + name):
                        ended = completed.wait(duration)
                    print(f"AF3_WINDOW {name} {stamp:.6f} {time.perf_counter() - start:.6f}", flush=True)
                if ended:
                    break
        except Exception as exc:
            failures.append(exc)

    collector = threading.Thread(target=capture, name="af3-xprof-window")
    collector.start()
    try:
        result = jax.block_until_ready(executable(*arguments))
    finally:
        completed.set()
        collector.join()
    if failures:
        raise RuntimeError("XProf window failed") from failures[0]
    return result
