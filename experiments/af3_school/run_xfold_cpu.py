"""Run one isolated xfold CPU inference and record its process metrics."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time


parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--threads", type=int, default=2)
parser.add_argument("--timeout", type=int, default=1800)
parser.add_argument(
    "--variant", choices=("xfold-cpu", "xfold-cpu-recycle11", "xfold-cpu-recycle11-noise", "xfold-cpu-recycle11-noise-profile", "xfold-cpu-recycle11-noise-diffprofile", "xfold-cpu-recycle11-noise-transformerprofile", "xfold-cpu-recycle11-noise-blockprofile", "xfold-cpu-recycle11-noise-qkv", "xfold-cpu-recycle11-noise-no-unused-pair", "xfold-cpu-recycle11-noise-atom-cache", "xfold-cpu-recycle11-noise-parallel5", "xfold-cpu-recycle11-noise-streams", "xfold-cpu-recycle11-noise-streams-parallel5"), default="xfold-cpu"
)
args = parser.parse_args()
assert args.threads > 0 and args.timeout > 0

root = Path.home() / "bishe"
source = root / args.variant
log = root / "logs" / f"{args.name}.log"
metrics_path = root / "logs" / f"{args.name}.json"
output = root / "outputs" / args.name
if output.exists() or log.exists() or metrics_path.exists():
    raise SystemExit(f"Run name already used: {args.name}")

env = dict(os.environ)
env.update(
    OMP_NUM_THREADS=str(args.threads),
    MKL_NUM_THREADS=str(args.threads),
    OPENBLAS_NUM_THREADS=str(args.threads),
    JAX_PLATFORMS="cpu",
    CUDA_VISIBLE_DEVICES="-1",
    PYTHONUNBUFFERED="1",
)
command = [
    "/var/tmp/researcher-af3/env/bin/python",
    str(source / "run_alphafold.py"),
    f"--json_path={args.input.resolve()}",
    f"--model_dir={root / 'cpu-weights'}",
    "--norun_data_pipeline",
    f"--output_dir={output}",
    "--fastnn=False",
]

os.nice(10)
start = time.monotonic()
usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
timed_out = False
with log.open("x") as handle:
    try:
        result = subprocess.run(
            command,
            cwd=source,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
        )
        code = result.returncode
    except subprocess.TimeoutExpired:
        timed_out, code = True, 124

usage = resource.getrusage(resource.RUSAGE_CHILDREN)
metrics = {
    "command": command,
    "returncode": code,
    "timed_out": timed_out,
    "threads": args.threads,
    "variant": args.variant,
    "wall_seconds": time.monotonic() - start,
    "peak_rss_kib": usage.ru_maxrss,
    "user_seconds": usage.ru_utime - usage_before.ru_utime,
    "system_seconds": usage.ru_stime - usage_before.ru_stime,
}
with metrics_path.open("x") as handle:
    json.dump(metrics, handle, indent=2)
print(json.dumps(metrics, indent=2))
raise SystemExit(code)
