"""Create an isolated xfold copy with diffusion-head substage timings."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise-profile"
target = base / "xfold-cpu-recycle11-noise-diffprofile"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)


def replace_once(path: Path, before: str, after: str) -> None:
    content = path.read_text()
    if content.count(before) != 1:
        raise SystemExit(f"Expected one match in {path}, found {content.count(before)}: {before[:80]!r}")
    path.write_text(content.replace(before, after, 1))


head = target / "xfold/nn/diffusion_head.py"
replace_once(head, "import torch\n", "import time\n\nimport torch\n")
replace_once(
    head,
    "        self.fourier_embeddings = FourierEmbeddings(dim=256)\n",
    "        self.fourier_embeddings = FourierEmbeddings(dim=256)\n"
    "        self.profile_sums = {key: 0.0 for key in (\n"
    "            'conditioning', 'position_prep', 'atom_encoder',\n"
    "            'single_projection', 'transformer', 'output_norm',\n"
    "            'atom_decoder', 'scaling_output'\n"
    "        )}\n"
    "        self.profile_calls = 0\n",
)
replace_once(head, "        # Get conditioning\n", "        profile_t0 = time.perf_counter()\n        # Get conditioning\n")
replace_once(head, "        # Extract features\n", "        profile_t1 = time.perf_counter()\n        # Extract features\n")
replace_once(head, "        enc = self.atom_cross_att_encoder(\n", "        profile_t2 = time.perf_counter()\n        enc = self.atom_cross_att_encoder(\n")
replace_once(head, "        act = enc.token_act\n", "        profile_t3 = time.perf_counter()\n        act = enc.token_act\n")
replace_once(head, "        act = self.transformer(\n", "        profile_t4 = time.perf_counter()\n        act = self.transformer(\n")
replace_once(head, "        act = self.output_norm(act)\n", "        profile_t5 = time.perf_counter()\n        act = self.output_norm(act)\n        profile_t6 = time.perf_counter()\n")
replace_once(head, "        skip_scaling = SIGMA_DATA**2 / (noise_level**2 + SIGMA_DATA**2)\n", "        profile_t7 = time.perf_counter()\n        skip_scaling = SIGMA_DATA**2 / (noise_level**2 + SIGMA_DATA**2)\n")
replace_once(
    head,
    "        return (\n            skip_scaling * positions_noisy + out_scaling * position_update\n        ) * atom_mask[..., None]\n",
    "        result = (\n            skip_scaling * positions_noisy + out_scaling * position_update\n        ) * atom_mask[..., None]\n"
    "        profile_t8 = time.perf_counter()\n"
    "        for key, seconds in (\n"
    "            ('conditioning', profile_t1 - profile_t0),\n"
    "            ('position_prep', profile_t2 - profile_t1),\n"
    "            ('atom_encoder', profile_t3 - profile_t2),\n"
    "            ('single_projection', profile_t4 - profile_t3),\n"
    "            ('transformer', profile_t5 - profile_t4),\n"
    "            ('output_norm', profile_t6 - profile_t5),\n"
    "            ('atom_decoder', profile_t7 - profile_t6),\n"
    "            ('scaling_output', profile_t8 - profile_t7),\n"
    "        ):\n"
    "            self.profile_sums[key] += seconds\n"
    "        self.profile_calls += 1\n"
    "        return result\n",
)

model = target / "xfold/alphafold3.py"
replace_once(
    model,
    "        return {\n            'diffusion_samples': samples,\n",
    "        print('CPU_DIFFUSION_PROFILE ' + json.dumps({\n"
    "            'calls': self.diffusion_head.profile_calls,\n"
    "            'seconds': self.diffusion_head.profile_sums,\n"
    "        }))\n"
    "        return {\n            'diffusion_samples': samples,\n",
)
print(target)
