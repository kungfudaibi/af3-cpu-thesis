"""Create an isolated xfold CPU variant sampling five structures in parallel."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise"
target = base / "xfold-cpu-recycle11-noise-parallel5"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)
file = target / "xfold/alphafold3.py"
content = file.read_text()

before = "import torch\n"
after = "from concurrent.futures import ThreadPoolExecutor\n\nimport torch\n"
if content.count(before) != 1:
    raise SystemExit("Unexpected torch import count")
content = content.replace(before, after, 1)

before = (
    "        for sample_idx in range(num_samples):\n"
    "            for step_idx in range(self.diffusion_steps):\n"
    "                positions[sample_idx], noise_level[sample_idx] = self._apply_denoising_step(\n"
    "                    batch, embeddings, positions[sample_idx], noise_level[sample_idx], mask, noise_levels[1 + step_idx])\n"
)
after = (
    "        def run_sample(sample_idx: int):\n"
    "            # Inference mode is thread-local; enable it inside each worker.\n"
    "            with torch.inference_mode():\n"
    "                sample_positions = positions[sample_idx]\n"
    "                sample_noise_level = noise_level[sample_idx]\n"
    "                for step_idx in range(self.diffusion_steps):\n"
    "                    sample_positions, sample_noise_level = self._apply_denoising_step(\n"
    "                        batch, embeddings, sample_positions, sample_noise_level, mask, noise_levels[1 + step_idx])\n"
    "                return sample_positions, sample_noise_level\n\n"
    "        with ThreadPoolExecutor(max_workers=num_samples) as pool:\n"
    "            results = list(pool.map(run_sample, range(num_samples)))\n"
    "        for sample_idx, (sample_positions, sample_noise_level) in enumerate(results):\n"
    "            positions[sample_idx] = sample_positions\n"
    "            noise_level[sample_idx] = sample_noise_level\n"
)
if content.count(before) != 1:
    raise SystemExit("Unexpected diffusion sampling loop")
file.write_text(content.replace(before, after, 1))
print(target)
