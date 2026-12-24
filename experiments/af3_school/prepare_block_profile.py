"""Create an isolated xfold copy timing attention and transition internals."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise-transformerprofile"
target = base / "xfold-cpu-recycle11-noise-blockprofile"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)


def replace_once(path: Path, before: str, after: str) -> None:
    content = path.read_text()
    if content.count(before) != 1:
        raise SystemExit(f"Expected one match in {path}, found {content.count(before)}: {before[:80]!r}")
    path.write_text(content.replace(before, after, 1))


path = target / "xfold/nn/diffusion_transformer.py"
replace_once(
    path,
    "from xfold import fastnn\n",
    "from xfold import fastnn\n\n"
    "BLOCK_PROFILE = {key: 0.0 for key in (\n"
    "    'attn_norm', 'attn_qkv', 'attn_dot', 'attn_gate', 'attn_output',\n"
    "    'transition_norm', 'transition_glu', 'transition_output'\n"
    ")}\n",
)
replace_once(
    path,
    "    def forward(self, x: torch.Tensor, single_cond: Optional[torch.Tensor] = None) -> torch.Tensor:\n"
    "        x = self.adaptive_layernorm(x, single_cond)\n"
    "        c = fastnn.gated_linear_unit(x, self.transition1.weight.T)\n"
    "        return self.adaptive_zero_init(c, single_cond)\n",
    "    def forward(self, x: torch.Tensor, single_cond: Optional[torch.Tensor] = None) -> torch.Tensor:\n"
    "        t0 = time.perf_counter()\n"
    "        x = self.adaptive_layernorm(x, single_cond)\n"
    "        t1 = time.perf_counter()\n"
    "        c = fastnn.gated_linear_unit(x, self.transition1.weight.T)\n"
    "        t2 = time.perf_counter()\n"
    "        result = self.adaptive_zero_init(c, single_cond)\n"
    "        t3 = time.perf_counter()\n"
    "        BLOCK_PROFILE['transition_norm'] += t1 - t0\n"
    "        BLOCK_PROFILE['transition_glu'] += t2 - t1\n"
    "        BLOCK_PROFILE['transition_output'] += t3 - t2\n"
    "        return result\n",
)
replace_once(
    path,
    "        x = self.adaptive_layernorm(x, single_cond)\n\n"
    "        q = self.q_projection(x)\n",
    "        t0 = time.perf_counter()\n"
    "        x = self.adaptive_layernorm(x, single_cond)\n"
    "        t1 = time.perf_counter()\n\n"
    "        q = self.q_projection(x)\n",
)
replace_once(
    path,
    "        weighted_avg = fastnn.dot_product_attention(\n",
    "        t2 = time.perf_counter()\n"
    "        weighted_avg = fastnn.dot_product_attention(\n",
)
replace_once(
    path,
    "        weighted_avg = weighted_avg.squeeze(0)\n",
    "        t3 = time.perf_counter()\n"
    "        weighted_avg = weighted_avg.squeeze(0)\n",
)
replace_once(
    path,
    "        return self.adaptive_zero_init(weighted_avg, single_cond)\n",
    "        t4 = time.perf_counter()\n"
    "        result = self.adaptive_zero_init(weighted_avg, single_cond)\n"
    "        t5 = time.perf_counter()\n"
    "        BLOCK_PROFILE['attn_norm'] += t1 - t0\n"
    "        BLOCK_PROFILE['attn_qkv'] += t2 - t1\n"
    "        BLOCK_PROFILE['attn_dot'] += t3 - t2\n"
    "        BLOCK_PROFILE['attn_gate'] += t4 - t3\n"
    "        BLOCK_PROFILE['attn_output'] += t5 - t4\n"
    "        return result\n",
)

model = target / "xfold/alphafold3.py"
replace_once(
    model,
    "from xfold.nn import diffusion_head\n",
    "from xfold.nn import diffusion_head\n"
    "from xfold.nn import diffusion_transformer\n",
)
replace_once(
    model,
    "        return {\n            'diffusion_samples': samples,\n",
    "        print('CPU_BLOCK_PROFILE ' + json.dumps(diffusion_transformer.BLOCK_PROFILE))\n"
    "        return {\n            'diffusion_samples': samples,\n",
)
print(target)
