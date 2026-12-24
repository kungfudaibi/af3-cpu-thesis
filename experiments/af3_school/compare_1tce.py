#!/usr/bin/env python3
"""Compare fixed CPU and V100-reference 1TCE chain A structures."""

from pathlib import Path
import re
import subprocess

base = Path.home() / "bishe"
tool = base / "tools/USalign"
cpu = base / "outputs/xfold_cpu_recycle11_noise_1tce_msa_t2/107aa_1tce"
official = base / "outputs/official_v3_107aa_1tce_msa_v100fix/107aa_1tce"
native = base / "references/1TCE.cif"


def samples(folder: Path) -> list[Path]:
    return [folder / f"seed-1_sample-{i}/model.cif" for i in range(5)]


def compare(query: Path, reference: Path) -> tuple[float, int, float]:
    output = subprocess.run(
        [str(tool), str(query), str(reference)], check=True, text=True, capture_output=True
    ).stdout
    tm = re.findall(r"TM-score=\s*([\d.]+).*Structure_2", output)
    aligned = re.search(r"Aligned length=\s*(\d+), RMSD=\s*([\d.]+)", output)
    if len(tm) != 1 or not aligned:
        raise ValueError(f"US-align parse failed: {query} vs {reference}")
    return float(tm[0]), int(aligned[1]), float(aligned[2])


for name, folder in (("cpu", cpu), ("official_v100fix", official)):
    print(name, "vs native chain A (TM normalized by native length)")
    for i, path in enumerate(samples(folder)):
        print(i, compare(path, native))
    print(name, "internal pairwise TM")
    paths = samples(folder)
    for i in range(4):
        print(i, [compare(paths[i], paths[j])[0] for j in range(i + 1, 5)])

print("cpu vs official_v100fix (TM normalized by official length)")
for i, a in enumerate(samples(cpu)):
    print(i, [compare(a, b)[0] for b in samples(official)])
