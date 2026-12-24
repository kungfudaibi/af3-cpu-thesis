"""Create an xfold CPU variant caching fixed per-atom conditioning in eval."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise"
target = base / "xfold-cpu-recycle11-noise-atom-cache"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)
file = target / "xfold/nn/atom_cross_attention.py"
content = file.read_text()

before = "        self.c_query = 128\n        self.atom_transformer_encoder = DiffusionCrossAttTransformer(\n"
after = (
    "        self.c_query = 128\n"
    "        self._cached_condition_batch = None\n"
    "        self._cached_condition_act = None\n"
    "        self.atom_transformer_encoder = DiffusionCrossAttTransformer(\n"
)
if content.count(before) != 1:
    raise SystemExit("Cannot locate encoder cache initialization point")
content = content.replace(before, after, 1)

before = "        token_atoms_single_cond, _ = self._per_atom_conditioning(batch)\n"
after = (
    "        if self.training:\n"
    "            token_atoms_single_cond, _ = self._per_atom_conditioning(batch)\n"
    "        else:\n"
    "            if self._cached_condition_batch is not batch:\n"
    "                token_atoms_single_cond, _ = self._per_atom_conditioning(batch)\n"
    "                self._cached_condition_batch = batch\n"
    "                self._cached_condition_act = token_atoms_single_cond\n"
    "            else:\n"
    "                token_atoms_single_cond = self._cached_condition_act\n"
)
if content.count(before) != 1:
    raise SystemExit("Cannot locate per-atom conditioning call")
file.write_text(content.replace(before, after, 1))
print(target)
