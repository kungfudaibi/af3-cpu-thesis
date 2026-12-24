"""Create isolated serial and parallel CPU variants with per-sample RNG streams."""

from pathlib import Path
import shutil


root = Path.home() / "bishe"
source = root / "xfold-cpu-recycle11-noise"
serial = root / "xfold-cpu-recycle11-noise-streams"
parallel = root / "xfold-cpu-recycle11-noise-streams-parallel5"
for target in (serial, parallel):
    if target.exists():
        raise SystemExit(f"Target exists: {target}")


def replace_once(content: str, before: str, after: str) -> str:
    if content.count(before) != 1:
        raise SystemExit(f"Expected one occurrence, got {content.count(before)}: {before[:80]!r}")
    return content.replace(before, after, 1)


shutil.copytree(source, serial)
head_file = serial / "xfold/nn/diffusion_head.py"
head = head_file.read_text()
head = replace_once(head, "def random_rotation(device, dtype):", "def random_rotation(device, dtype, generator):")
head = replace_once(head, "torch.randn(size=(2, 3), dtype=dtype, device=device)", "torch.randn(size=(2, 3), dtype=dtype, device=device, generator=generator)")
head = replace_once(
    head,
    "def random_augmentation(\n    positions: torch.Tensor,\n    mask: torch.Tensor,\n) -> torch.Tensor:",
    "def random_augmentation(\n    positions: torch.Tensor,\n    mask: torch.Tensor,\n    generator: torch.Generator,\n) -> torch.Tensor:",
)
head = replace_once(
    head,
    "rot = random_rotation(device=positions.device, dtype=positions.dtype)",
    "rot = random_rotation(device=positions.device, dtype=positions.dtype, generator=generator)",
)
head = replace_once(
    head,
    "size=(3,), dtype=positions.dtype, device=positions.device)",
    "size=(3,), dtype=positions.dtype, device=positions.device, generator=generator)",
)
head_file.write_text(head)

model_file = serial / "xfold/alphafold3.py"
model = model_file.read_text()
model = replace_once(
    model,
    "        noise_level: torch.Tensor\n    ) -> tuple[torch.Tensor, torch.Tensor]:",
    "        noise_level: torch.Tensor,\n        generator: torch.Generator\n    ) -> tuple[torch.Tensor, torch.Tensor]:",
)
model = replace_once(
    model,
    "            positions=positions, mask=mask\n",
    "            positions=positions, mask=mask, generator=generator\n",
)
model = replace_once(
    model,
    "torch.randn(size=positions.shape, device=noise_scale.device)",
    "torch.randn(size=positions.shape, device=noise_scale.device, generator=generator)",
)
model = replace_once(
    model,
    "        positions = torch.randn(\n            (num_samples,) + mask.shape + (3,), device=device)",
    "        # Independent streams make sample results invariant to worker scheduling.\n"
    "        sample_generators = [\n"
    "            torch.Generator(device=device).manual_seed(torch.initial_seed() + i)\n"
    "            for i in range(num_samples)\n"
    "        ]\n"
    "        positions = torch.stack([\n"
    "            torch.randn(mask.shape + (3,), device=device, generator=sample_generators[i])\n"
    "            for i in range(num_samples)\n"
    "        ])",
)
before_loop = (
    "        for sample_idx in range(num_samples):\n"
    "            for step_idx in range(self.diffusion_steps):\n"
    "                positions[sample_idx], noise_level[sample_idx] = self._apply_denoising_step(\n"
    "                    batch, embeddings, positions[sample_idx], noise_level[sample_idx], mask, noise_levels[1 + step_idx])\n"
)
serial_loop = (
    "        for sample_idx in range(num_samples):\n"
    "            for step_idx in range(self.diffusion_steps):\n"
    "                positions[sample_idx], noise_level[sample_idx] = self._apply_denoising_step(\n"
    "                    batch, embeddings, positions[sample_idx], noise_level[sample_idx],\n"
    "                    mask, noise_levels[1 + step_idx], sample_generators[sample_idx])\n"
)
model = replace_once(model, before_loop, serial_loop)
model_file.write_text(model)

shutil.copytree(serial, parallel)
parallel_file = parallel / "xfold/alphafold3.py"
model = parallel_file.read_text()
model = replace_once(model, "import torch\n", "from concurrent.futures import ThreadPoolExecutor\n\nimport torch\n")
parallel_loop = (
    "        def run_sample(sample_idx: int):\n"
    "            # Inference mode is thread-local. Each worker owns one RNG stream.\n"
    "            with torch.inference_mode():\n"
    "                sample_positions = positions[sample_idx]\n"
    "                sample_noise_level = noise_level[sample_idx]\n"
    "                for step_idx in range(self.diffusion_steps):\n"
    "                    sample_positions, sample_noise_level = self._apply_denoising_step(\n"
    "                        batch, embeddings, sample_positions, sample_noise_level,\n"
    "                        mask, noise_levels[1 + step_idx], sample_generators[sample_idx])\n"
    "                return sample_positions, sample_noise_level\n\n"
    "        with ThreadPoolExecutor(max_workers=num_samples) as pool:\n"
    "            results = list(pool.map(run_sample, range(num_samples)))\n"
    "        for sample_idx, (sample_positions, sample_noise_level) in enumerate(results):\n"
    "            positions[sample_idx] = sample_positions\n"
    "            noise_level[sample_idx] = sample_noise_level\n"
)
model = replace_once(model, serial_loop, parallel_loop)
parallel_file.write_text(model)
print(serial)
print(parallel)
