"""Create an isolated xfold copy timing Diffusion Transformer submodules."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise-diffprofile"
target = base / "xfold-cpu-recycle11-noise-transformerprofile"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)


def replace_once(path: Path, before: str, after: str) -> None:
    content = path.read_text()
    if content.count(before) != 1:
        raise SystemExit(f"Expected one match in {path}, found {content.count(before)}: {before[:80]!r}")
    path.write_text(content.replace(before, after, 1))


transformer = target / "xfold/nn/diffusion_transformer.py"
replace_once(transformer, "import torch\n", "import time\n\nimport torch\n")
replace_once(
    transformer,
    "        self.transition_block = nn.ModuleList(\n"
    "            [DiffusionTransition(self.c_act, self.c_single_cond, use_single_cond=True) for _ in range(self.num_blocks)])\n",
    "        self.transition_block = nn.ModuleList(\n"
    "            [DiffusionTransition(self.c_act, self.c_single_cond, use_single_cond=True) for _ in range(self.num_blocks)])\n"
    "        self.profile_sums = {'pair_preparation': 0.0, 'self_attention': 0.0, 'transition': 0.0}\n"
    "        self.profile_calls = 0\n",
)
replace_once(
    transformer,
    "        pair_act = self.pair_input_layer_norm(pair_cond)\n\n"
    "        for super_block_i in range(self.num_super_blocks):\n",
    "        profile_pair_t0 = time.perf_counter()\n"
    "        pair_act = self.pair_input_layer_norm(pair_cond)\n"
    "        self.profile_sums['pair_preparation'] += time.perf_counter() - profile_pair_t0\n\n"
    "        for super_block_i in range(self.num_super_blocks):\n",
)
replace_once(
    transformer,
    "            pair_logits = self.pair_logits_projection[super_block_i](pair_act)\n"
    "            pair_logits = einops.rearrange(\n"
    "                pair_logits, 'n s (b h) -> b h n s', h=self.num_head)\n"
    "            for j in range(self.super_block_size):\n"
    "                act += self.self_attention[super_block_i * self.super_block_size + j](\n"
    "                    act, mask, pair_logits[j, ...], single_cond)\n"
    "                act += self.transition_block[super_block_i *\n"
    "                                             self.super_block_size + j](act, single_cond)\n\n"
    "        return act\n",
    "            profile_pair_t0 = time.perf_counter()\n"
    "            pair_logits = self.pair_logits_projection[super_block_i](pair_act)\n"
    "            pair_logits = einops.rearrange(\n"
    "                pair_logits, 'n s (b h) -> b h n s', h=self.num_head)\n"
    "            self.profile_sums['pair_preparation'] += time.perf_counter() - profile_pair_t0\n"
    "            for j in range(self.super_block_size):\n"
    "                block_idx = super_block_i * self.super_block_size + j\n"
    "                profile_t0 = time.perf_counter()\n"
    "                act += self.self_attention[block_idx](\n"
    "                    act, mask, pair_logits[j, ...], single_cond)\n"
    "                self.profile_sums['self_attention'] += time.perf_counter() - profile_t0\n"
    "                profile_t0 = time.perf_counter()\n"
    "                act += self.transition_block[block_idx](act, single_cond)\n"
    "                self.profile_sums['transition'] += time.perf_counter() - profile_t0\n\n"
    "        self.profile_calls += 1\n"
    "        return act\n",
)

model = target / "xfold/alphafold3.py"
replace_once(
    model,
    "        return {\n            'diffusion_samples': samples,\n",
    "        print('CPU_TRANSFORMER_PROFILE ' + json.dumps({\n"
    "            'calls': self.diffusion_head.transformer.profile_calls,\n"
    "            'seconds': self.diffusion_head.transformer.profile_sums,\n"
    "        }))\n"
    "        return {\n            'diffusion_samples': samples,\n",
)
print(target)
