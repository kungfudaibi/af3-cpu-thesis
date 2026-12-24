"""Compare parallel and sequential 2JO9 predictions against the NMR reference."""

from pathlib import Path
import re
import subprocess


root = Path.home() / "bishe"
usalign = root / "tools/USalign"
native = root / "references/2JO9.cif"
folders = {
    "serial_fixed": root / "outputs/xfold_cpu_recycle11_noise_2jo9_msa_t2/37aa_2jo9",
    "parallel_trial1": root / "outputs/xfold_cpu_recycle11_noise_parallel5_2jo9_t4_trial1/37aa_2jo9",
    "official_fixed": root / "outputs/official_v3_37aa_2jo9_msa_v100fix/37aa_2jo9",
}


def tm_ref(query: Path) -> tuple[float, int, float]:
    output = subprocess.run(
        [str(usalign), str(query), str(native)],
        check=True, capture_output=True, text=True,
    ).stdout
    aligned = re.search(r"Aligned length=\s*(\d+), RMSD=\s*([\d.]+)", output)
    tm = re.search(r"TM-score=\s*([\d.]+).*Structure_2", output)
    if aligned is None or tm is None:
        raise ValueError(f"Could not parse US-align output for {query}")
    return float(tm[1]), int(aligned[1]), float(aligned[2])


for name, folder in folders.items():
    print(name)
    values = []
    for sample in range(5):
        model = folder / f"seed-1_sample-{sample}/model.cif"
        tm, aligned, rmsd = tm_ref(model)
        values.append(tm)
        print(f"  sample {sample}: TM_ref={tm:.5f}, aligned={aligned}, RMSD={rmsd:.2f}")
    print(f"  TM_ref range={min(values):.5f}-{max(values):.5f}")
