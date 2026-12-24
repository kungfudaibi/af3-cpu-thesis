"""Make an isolated xfold CPU variant with the diffusion noise overwrite removed."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11"
target = base / "xfold-cpu-recycle11-noise"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)
file = target / "xfold/alphafold3.py"
content = file.read_text()
old = "        noise = noise_scale * \\\n            torch.randn(size=positions.shape, device=noise_scale.device)\n        noise = noise_scale\n"
new = "        noise = noise_scale * \\\n            torch.randn(size=positions.shape, device=noise_scale.device)\n"
if content.count(old) != 1:
    raise SystemExit("Expected single noise overwrite was not found")
file.write_text(content.replace(old, new))
print(target)
