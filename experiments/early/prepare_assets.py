"""Prepare official weights and competition input without changing model settings."""
from pathlib import Path
import json
import zstandard
import jax
import numpy as np

root = Path('/home/researcher/af3-cpu-experiment')
weights = root / 'weights'
output = weights / 'af3.bin'
if not output.exists():
    with (weights / 'af3.bin.zst').open('rb') as src, output.open('xb') as dst:
        zstandard.ZstdDecompressor().copy_stream(src, dst)
# Exactly the deterministic constants in AF3 v3.0.0 diffusion_head.py.
w_key, b_key = jax.random.split(jax.random.PRNGKey(42))
np.save(weights / 'fourier_weight.npy', np.asarray(jax.random.normal(w_key, shape=[256])))
np.save(weights / 'fourier_bias.npy', np.asarray(jax.random.uniform(b_key, shape=[256])))
destination = root / 'inputs'
destination.mkdir(exist_ok=True)
# Competition archive is no longer available. RCSB 2JO9 chain A sequence:
# https://www.rcsb.org/fasta/entry/2JO9/display
# This is a single-sequence smoke test, NOT the competition processed input.
sequence = 'GAMGPLPPGWEKRTDSNGRVYFVNHNTRITQWEDPRS'
assert len(sequence) == 37
sample = dict(name='2JO9_A_single_sequence_smoke', modelSeeds=[1],
              dialect='alphafold3', version=1,
              sequences=[dict(protein=dict(id='A', sequence=sequence,
                  unpairedMsa='', pairedMsa='', templates=[]))])
(destination / '37aa_2JO9.json').write_text(json.dumps(sample, indent=2))
print('Prepared official weights, deterministic Fourier constants, and single-sequence 37aa smoke input.')
