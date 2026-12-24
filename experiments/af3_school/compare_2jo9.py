#!/usr/bin/env python3
"""Compare 2JO9 chain A structures with a fixed US-align build."""

from pathlib import Path
import re
import subprocess

base = Path.home() / "bishe"
usalign = base / "tools/USalign"
root = base / "outputs"
cpu = root / "xfold_cpu_recycle11_2jo9_msa_t2/37aa_2jo9"
cpu10 = root / "xfold_cpu_2jo9_msa_t2/37aa_2jo9"
cpu_fixed = root / "xfold_cpu_recycle11_noise_2jo9_msa_t2/37aa_2jo9"
official = root / "official_v3_37aa_2jo9_msa/37aa_2jo9"
official_v100fix = root / "official_v3_37aa_2jo9_msa_v100fix/37aa_2jo9"
native = base / "references/2JO9.cif"


def score(query: Path, ref: Path) -> tuple[float, int, float, float]:
    result = subprocess.run(
        [str(usalign), str(query), str(ref)],
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    match = re.search(r"Aligned length=\s*(\d+), RMSD=\s*([\d.]+), Seq_ID=n_identical/n_aligned=\s*([\d.]+)", result)
    tm = re.findall(r"TM-score=\s*([\d.]+).*Structure_2", result)
    if not match or len(tm) != 1:
        raise ValueError(f"Cannot parse US-align output for {query} vs {ref}")
    return float(tm[0]), int(match[1]), float(match[2]), float(match[3])


def samples(path: Path) -> list[Path]:
    return [path / f"seed-1_sample-{i}/model.cif" for i in range(5)]


for name, folder in (("cpu10", cpu10), ("cpu11", cpu), ("cpu11_noise", cpu_fixed), ("official", official), ("official_v100fix", official_v100fix)):
    print(f"{name} vs 2JO9 NMR first conformer, chain A")
    for i, file in enumerate(samples(folder)):
        tm, aligned, rmsd, identity = score(file, native)
        print(f"sample {i}: TM_ref={tm:.5f}, aligned={aligned}, RMSD={rmsd:.2f}, identity={identity:.3f}")

print("CPU11 vs official, TM normalized by official length")
for i, a in enumerate(samples(cpu)):
    vals = [score(a, b)[0] for b in samples(official)]
    print(f"cpu sample {i}: " + " ".join(f"{x:.5f}" for x in vals))

print("CPU11 noise fixed vs official V100 fixed, TM normalized by official length")
for i, a in enumerate(samples(cpu_fixed)):
    vals = [score(a, b)[0] for b in samples(official_v100fix)]
    print(f"cpu sample {i}: " + " ".join(f"{x:.5f}" for x in vals))

for name, folder in (("cpu11", cpu), ("cpu11_noise", cpu_fixed), ("official", official), ("official_v100fix", official_v100fix)):
    print(f"{name} internal pairwise TM")
    files = samples(folder)
    for i in range(5):
        vals = [score(files[i], files[j])[0] for j in range(i + 1, 5)]
        if vals:
            print(f"sample {i}: " + " ".join(f"{x:.5f}" for x in vals))
