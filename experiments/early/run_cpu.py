"""Bounded experiment launcher; invoke inside the documented systemd resource cap."""
from pathlib import Path
import json
import os
import resource
import subprocess
import time

root = Path('/home/researcher/af3-cpu-experiment')
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
           OPENBLAS_NUM_THREADS='2', JAX_PLATFORMS='cpu',
           CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1')
command = [str(root / '.venv/bin/python'), 'run_alphafold.py',
           '--json_path=' + str(root / 'inputs/37aa_2JO9.json'),
           '--model_dir=' + str(root / 'weights'), '--norun_data_pipeline',
           '--output_dir=' + str(root / 'output'), '--fastnn=False']
start = time.monotonic()
timed_out = False
with (root / 'logs/inference.log').open('x') as log:
    try:
        result = subprocess.run(command, cwd=root / 'xfold', env=env,
                                stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        code = result.returncode
    except subprocess.TimeoutExpired:
        timed_out, code = True, 124
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
metrics = dict(command=command, returncode=code, timed_out=timed_out,
               wall_seconds=time.monotonic()-start, peak_rss_kib=usage.ru_maxrss,
               user_seconds=usage.ru_utime, system_seconds=usage.ru_stime)
(root / 'logs/metrics.json').write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2), flush=True)
raise SystemExit(code)
