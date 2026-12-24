"""Compare parallel and sequential 1TCE predictions against the reference."""

from pathlib import Path
import re
import subprocess


root = Path.home() / "bishe"
usalign = root / "tools/USalign"
native = root / "references/1TCE.cif"
folders = {
    "serial_fixed": root / "outputs/xfold_cpu_recycle11_noise_1tce_msa_t2/107aa_1tce",
    "parallel_trial1": root / "outputs/xfold_cpu_recycle11_noise_parallel5_1tce_t4_trial1/107aa_1tce",
    "official_fixed": root / "outputs/official_v3_107aa_1tce_msa_v100fix/107aa_1tce",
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
