"""Run a fixed 1TCE cache/Eigen benchmark against the official v3.0.5 CPU backend."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time


INPUT = Path('/inputs/107aa_1TCE.json')
JOB_NAME = INPUT.stem
CHECKSUM = '5503fb206c126db2a9a23228e34c8ffd238a95f11ee1827b9701d81fded1e7e0'
RESULTS = Path('/results')
SOURCE = '/opt/alphafold3/run_alphafold.py'
WEIGHTS = Path('/models/af3.bin.zst')
WEIGHTS_SHA256 = '74d0258616917cd122f5eab6d076afe4a8930e96823851e65e4f777dfb1f33ff'


def parse_geometry(folder):
    import numpy as np
    from alphafold3.cpp import cif_dict

    with (folder / f'{JOB_NAME}_ranking_scores.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    scores = {int(row['sample']): float(row['ranking_score']) for row in rows}
    if len(rows) != 5 or set(scores) != set(range(5)) or not all(map(math.isfinite, scores.values())):
        raise ValueError(f'Unexpected ranking output in {folder}')
    geometry = []
    for index in range(5):
        sample = f'seed-1_sample-{index}'
        cif = cif_dict.from_string((folder / sample / f'{JOB_NAME}_{sample}_model.cif').read_text())
        atom_keys = tuple(tuple(cif[f'_atom_site.{field}']) for field in
                          ('label_asym_id', 'label_seq_id', 'label_atom_id'))
        xyz = np.array([cif[f'_atom_site.Cartn_{axis}'] for axis in 'xyz'], dtype=float).T
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError(f'Invalid coordinates in {folder}, sample {index}')
        geometry.append((atom_keys, xyz))
    return scores, geometry


def compare(first, second):
    import numpy as np

    ref_scores, ref_geometry = parse_geometry(first)
    scores, geometry = parse_geometry(second)
    max_delta = 0.0
    for (ref_atoms, reference), (atoms, coordinates) in zip(ref_geometry, geometry, strict=True):
        if ref_atoms != atoms:
            raise ValueError('Atom identities differ between runs')
        max_delta = max(max_delta, float(np.max(np.abs(reference - coordinates))))
    return {'max_coordinate_delta_angstrom': max_delta,
            'max_ranking_delta': max(abs(ref_scores[i] - scores[i]) for i in scores)}


def run_trial(directory, cpus, eigen, cache, ref, *, xla_flags=(), timeout=2700):
    import resource

    name = directory.name
    output = directory / 'output'
    directory.mkdir()
    cpulist = ','.join(map(str, cpus))
    flags = ' '.join((f'--xla_cpu_multi_thread_eigen={str(eigen).lower()}', *xla_flags))
    env = {**os.environ, 'XLA_FLAGS': flags,
           'JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS': '0',
           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    cmd = ['taskset', '-c', cpulist, sys.executable, '-u', SOURCE,
           '--jax_backend=cpu', '--flash_attention_implementation=xla', '--norun_data_pipeline',
           '--nocompress_large_output_files',
           f'--json_path={INPUT}', '--model_dir=/models', f'--output_dir={output}',
           f'--jax_compilation_cache_dir={cache}']
    start = time.monotonic()
    print(f'START {name}, CPUs {cpulist}, cache files {count_cache(cache)}', flush=True)
    with (directory / 'run.log').open('x') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)
    elapsed = time.monotonic() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    timing = (directory / 'run.log').read_text()
    model = re.search(r'Running model inference with seed 1 took\s+([\d.]+) seconds', timing)
    features = re.search(r'Featurising data with 1 seed\(s\) took\s+([\d.]+) seconds', timing)
    if not model or not features:
        raise ValueError(f'Missing official timings in {directory / "run.log"}')
    result = {'name': name, 'wall_seconds': elapsed, 'model_seconds': float(model[1]),
              'featurisation_seconds': float(features[1]),
              'cpu_seconds': usage.ru_utime + usage.ru_stime, 'peak_rss_kib': usage.ru_maxrss,
              'cache_files_after': count_cache(cache)}
    actual = output / JOB_NAME
    result['correctness'] = compare(Path(ref), actual) if ref else compare(actual, actual)
    (directory / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')


def count_cache(cache):
    return sum(1 for item in Path(cache).rglob('*') if item.is_file())


def wait_for_idle(cpus):
    siblings = set()
    for cpu in cpus:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        for interval in topology.read_text().strip().split(','):
            endpoints = list(map(int, interval.split('-')))
            siblings.update(f'cpu{item}' for item in range(endpoints[0], endpoints[-1] + 1))

    def snapshot():
        ticks = {}
        for line in Path('/proc/stat').read_text().splitlines():
            cpu, *fields = line.split()
            if cpu in siblings:
                values = list(map(int, fields[:8]))
                ticks[cpu] = (values[3], sum(values))
        return ticks

    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        before = snapshot()
        time.sleep(5)
        after = snapshot()
        idle = min((idle_end - before[cpu][0]) / max(1, total_end - before[cpu][1])
                   for cpu, (idle_end, total_end) in after.items())
        memory = re.search(r'^MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text(), re.M)
        free_gib = round(int(memory[1]) / 1024**2, 2)
        if idle >= 0.6 and free_gib >= 20:
            return {'worst_smt_idle_fraction': idle, 'host_available_gib': free_gib}
        print(f'Waiting for resources: minimum CPU idle {idle:.1%}, available RAM {free_gib} GiB', flush=True)
        time.sleep(30)
    raise TimeoutError('Host resources did not meet the start threshold for one hour')


def summarize(runs):
    table = {}
    for run in runs:
        key = f"{run['cores']}-core-eigen-{run['eigen']}-{run['cache_state']}"
        table.setdefault(key, []).append(run)
    return {key: {'n': len(group), 'wall_median_seconds': median(run['wall_seconds'] for run in group),
                  'model_median_seconds': median(run['model_seconds'] for run in group)
                  if all(run['model_seconds'] is not None for run in group) else None}
            for key, group in table.items()}


def prepare_runtime(state, save):
    import jax

    print(f'JAX {jax.__version__}, CPU devices {jax.devices("cpu")}', flush=True)
    deadline = time.monotonic() + 12 * 3600
    ccd = Path('/ccd/components.cif')
    state['status'] = 'waiting_ccd'
    save()
    wait_for_asset(ccd, deadline)
    with ccd.open('rb') as handle:
        state['ccd_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    subprocess.run(['/opt/af3-venv/bin/build_data'], check=True, timeout=1200)

    state['status'] = 'waiting_weights'
    save()
    wait_for_asset(WEIGHTS, deadline)
    with WEIGHTS.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != WEIGHTS_SHA256:
            raise ValueError('Unexpected official model-weight checksum')
    print('Official weights verified', flush=True)


def wait_for_asset(path, deadline):
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Asset not staged within 12 hours: {path}')
        time.sleep(20)


def main():
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 10:
        raise ValueError('Bind this container to the 10 validated physical cores')
    if hashlib.sha256(INPUT.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError('Unexpected benchmark input checksum')

    state = {'status': 'starting', 'input_sha256': CHECKSUM, 'revision': '78618da18df7caddc017e3f1ddfb7f876e8c764c',
             'assigned_cpus': cpus, 'runs': []}
    report = RESULTS / 'summary.json'
    temporary = report.with_suffix('.tmp')

    def save():
        state['aggregate'] = summarize(state['runs'])
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(report)

    save()
    reference = ''
    try:
        prepare_runtime(state, save)
        for cores in (5, 10):
            for eigen in (True, False):
                for index, cache_state in enumerate(('cold', 'warm', 'warm', 'warm'), 1):
                    group = f'c{cores}-eigen-{str(eigen).lower()}'
                    cache = RESULTS / 'cache' / group
                    run = RESULTS / f'{group}-{cache_state}-{index}'
                    prior_entries = count_cache(cache)
                    if (cache_state == 'cold' and prior_entries) or (cache_state == 'warm' and not prior_entries):
                        raise RuntimeError(f'Unexpected compilation cache state for {run.name}: {prior_entries}')
                    state['active_run'] = run.name
                    state['status'] = 'waiting_resources'
                    save()
                    resources = wait_for_idle(cpus[:cores])
                    state['status'] = 'running'
                    save()
                    subprocess.run([sys.executable, __file__, '--trial', str(run),
                                    ','.join(map(str, cpus[:cores])), str(eigen), str(cache), reference], check=True)
                    metrics = json.loads((run / 'metrics.json').read_text())
                    state['runs'].append({**metrics, 'cores': cores, 'eigen': eigen,
                                          'cache_state': cache_state, 'cache_files_before': prior_entries,
                                          'resources_at_start': resources})
                    if not reference:
                        reference = str(run / 'output' / JOB_NAME)
                    save()
        state['status'] = 'complete'
        state.pop('active_run', None)
    except Exception as error:
        state.update(status='stopped', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--trial']:
        _, _, directory, cpus, eigen, cache, ref = sys.argv
        run_trial(Path(directory), [int(cpu) for cpu in cpus.split(',')], eigen == 'True', Path(cache), ref)
    else:
        main()
