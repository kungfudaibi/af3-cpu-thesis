"""Check that a small AlphaFold 3 run produced readable artifacts."""

import csv
import math
import sys
from pathlib import Path

import numpy as np
from alphafold3.cpp import cif_dict


output = Path(sys.argv[1])
with (output / "ranking_scores.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 5, len(rows)
assert all(math.isfinite(float(row["ranking_score"])) for row in rows)

structures = sorted(output.glob("seed-1_sample-*/model.cif"))
assert len(structures) == 5, structures
for path in structures:
    cif = cif_dict.from_string(path.read_text())
    xyz = np.array(
        [
            cif["_atom_site.Cartn_x"],
            cif["_atom_site.Cartn_y"],
            cif["_atom_site.Cartn_z"],
        ],
        dtype=float,
    )
    assert xyz.shape[0] == 3 and xyz.shape[1] > 0
    assert np.isfinite(xyz).all()
    print(f"{path.parent.name}: {xyz.shape[1]} atoms, finite coordinates")

print("PASS: five readable CIFs and finite scores; biological accuracy is untested.")
