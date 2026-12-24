"""Create an xfold CPU variant omitting unused per-atom pair features."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise"
target = base / "xfold-cpu-recycle11-noise-no-unused-pair"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)
file = target / "xfold/nn/atom_cross_attention.py"
content = file.read_text()

old_annotation = "    def _per_atom_conditioning(self, batch: feat_batch.Batch) -> tuple[torch.Tensor, torch.Tensor]:"
if content.count(old_annotation) != 1:
    raise SystemExit("Unexpected _per_atom_conditioning signature")
content = content.replace(old_annotation, "    def _per_atom_conditioning(self, batch: feat_batch.Batch) -> torch.Tensor:", 1)

start = content.index("        # Compute pair conditioning\n", content.index(old_annotation.split(" -> ")[0]))
end_marker = "        return act, pair_act\n"
end = content.index(end_marker, start) + len(end_marker)
content = content[:start] + "        return act\n" + content[end:]

old_call = "        token_atoms_single_cond, _ = self._per_atom_conditioning(batch)\n"
if content.count(old_call) != 1:
    raise SystemExit("Unexpected _per_atom_conditioning call")
content = content.replace(old_call, "        token_atoms_single_cond = self._per_atom_conditioning(batch)\n", 1)
file.write_text(content)
print(target)
