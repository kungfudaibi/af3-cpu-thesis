"""Check serial and parallel per-sample-RNG predictions for numerical agreement."""

import csv
from pathlib import Path

import numpy as np
from alphafold3.cpp import cif_dict


root = Path.home() / "bishe/outputs"
serial = root / "xfold_cpu_recycle11_noise_streams_2jo9_t4_trial1/37aa_2jo9"
parallel = root / "xfold_cpu_recycle11_noise_streams_parallel5_2jo9_t4_trial1/37aa_2jo9"


def coordinates(path: Path) -> np.ndarray:
    cif = cif_dict.from_string(path.read_text())
    return np.array([
        cif["_atom_site.Cartn_x"],
        cif["_atom_site.Cartn_y"],
        cif["_atom_site.Cartn_z"],
    ], dtype=float).T


for i in range(5):
    rel = f"seed-1_sample-{i}/model.cif"
    a, b = serial / rel, parallel / rel
    cif_a, cif_b = cif_dict.from_string(a.read_text()), cif_dict.from_string(b.read_text())
    assert set(cif_a) == set(cif_b)
    differing_fields = [key for key in cif_a if cif_a[key] != cif_b[key]]
    x, y = coordinates(a), coordinates(b)
    assert x.shape == y.shape, (x.shape, y.shape)
    max_delta = float(np.max(np.abs(x - y)))
    print(f"sample {i}: max coordinate delta={max_delta:.6g} Å, differing CIF fields={differing_fields}")

for label, folder in (("serial", serial), ("parallel", parallel)):
    with (folder / "ranking_scores.csv").open(newline="") as handle:
        scores = [float(row["ranking_score"]) for row in csv.DictReader(handle)]
    print(f"{label} scores: {scores}")
