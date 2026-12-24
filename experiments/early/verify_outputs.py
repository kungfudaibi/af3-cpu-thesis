"""Check inference artifacts, not biological accuracy."""
from pathlib import Path
import csv
import json
import math
import numpy as np
from alphafold3.cpp import cif_dict

root = Path('/home/researcher/af3-cpu-experiment')
output = root / 'output/2jo9_a_single_sequence_smoke'
metrics = json.loads((root / 'logs/metrics.json').read_text())
assert metrics['returncode'] == 0 and not metrics['timed_out']
with (output / 'ranking_scores.csv').open() as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 5
assert all(math.isfinite(float(r['ranking_score'])) for r in rows)
structures = sorted(output.glob('seed-1_sample-*/model.cif'))
assert len(structures) == 5, structures
for path in structures:
    cif = cif_dict.from_string(path.read_text())
    xyz = np.array([cif['_atom_site.Cartn_x'], cif['_atom_site.Cartn_y'],
                    cif['_atom_site.Cartn_z']], dtype=float)
    assert xyz.shape[1] > 0 and np.isfinite(xyz).all()
    print(f'{path.parent.name}: {xyz.shape[1]} atoms, finite coordinates')
print('PASS: five readable CIFs, finite scores and coordinates, exit 0.')
print('This does not establish biological accuracy or competition equivalence.')
