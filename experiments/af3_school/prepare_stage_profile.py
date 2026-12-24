"""Create a separate xfold source copy with coarse CPU stage timings."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise"
target = base / "xfold-cpu-recycle11-noise-profile"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)
file = target / "xfold/alphafold3.py"
content = file.read_text()

changes = [
    ("import torch\n", "import json\nimport time\n\nimport torch\n"),
    (
        "        target_feat = self.create_target_feat_embedding(batch)\n",
        "        profile_t0 = time.perf_counter()\n"
        "        target_feat = self.create_target_feat_embedding(batch)\n",
    ),
    (
        "        for _ in range(self.num_recycles + 1):\n"
        "            embeddings = self.evoformer(\n"
        "                batch=batch,\n"
        "                prev=embeddings,\n"
        "                target_feat=target_feat\n"
        "            )\n\n"
        "        samples = self._sample_diffusion(batch, embeddings)\n",
        "        profile_t1 = time.perf_counter()\n"
        "        recycle_seconds = []\n"
        "        for _ in range(self.num_recycles + 1):\n"
        "            recycle_t0 = time.perf_counter()\n"
        "            embeddings = self.evoformer(\n"
        "                batch=batch,\n"
        "                prev=embeddings,\n"
        "                target_feat=target_feat\n"
        "            )\n"
        "            recycle_seconds.append(time.perf_counter() - recycle_t0)\n\n"
        "        profile_t2 = time.perf_counter()\n"
        "        samples = self._sample_diffusion(batch, embeddings)\n"
        "        profile_t3 = time.perf_counter()\n",
    ),
    (
        "        confidence_output_per_sample = []\n"
        "        for sample_dense_atom_position in samples['atom_positions']:\n"
        "            confidence_output_per_sample.append(self.confidence_head(\n"
        "                dense_atom_positions=sample_dense_atom_position,\n"
        "                embeddings=embeddings,\n"
        "                seq_mask=batch.token_features.mask,\n"
        "                token_atoms_to_pseudo_beta=batch.pseudo_beta_info.token_atoms_to_pseudo_beta,\n"
        "                asym_id=batch.token_features.asym_id\n"
        "            ))\n",
        "        confidence_output_per_sample = []\n"
        "        confidence_seconds = []\n"
        "        for sample_dense_atom_position in samples['atom_positions']:\n"
        "            confidence_t0 = time.perf_counter()\n"
        "            confidence_output_per_sample.append(self.confidence_head(\n"
        "                dense_atom_positions=sample_dense_atom_position,\n"
        "                embeddings=embeddings,\n"
        "                seq_mask=batch.token_features.mask,\n"
        "                token_atoms_to_pseudo_beta=batch.pseudo_beta_info.token_atoms_to_pseudo_beta,\n"
        "                asym_id=batch.token_features.asym_id\n"
        "            ))\n"
        "            confidence_seconds.append(time.perf_counter() - confidence_t0)\n",
    ),
    (
        "        distogram = self.distogram_head(batch, embeddings)\n\n"
        "        return {\n",
        "        profile_t4 = time.perf_counter()\n"
        "        distogram = self.distogram_head(batch, embeddings)\n"
        "        profile_t5 = time.perf_counter()\n"
        "        print('CPU_STAGE_PROFILE ' + json.dumps({\n"
        "            'target_and_init_seconds': profile_t1 - profile_t0,\n"
        "            'recycle_seconds': recycle_seconds,\n"
        "            'recycle_total_seconds': profile_t2 - profile_t1,\n"
        "            'diffusion_seconds': profile_t3 - profile_t2,\n"
        "            'confidence_seconds': confidence_seconds,\n"
        "            'confidence_total_seconds': profile_t4 - profile_t3,\n"
        "            'distogram_seconds': profile_t5 - profile_t4,\n"
        "            'forward_total_seconds': profile_t5 - profile_t0,\n"
        "        }))\n\n"
        "        return {\n",
    ),
]

for before, after in changes:
    if content.count(before) != 1:
        raise SystemExit(f"Expected one match, found {content.count(before)}: {before[:80]!r}")
    content = content.replace(before, after, 1)
file.write_text(content)
print(target)
