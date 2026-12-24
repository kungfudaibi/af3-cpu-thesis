"""Prepare the xfold CPU branch's weight and Fourier constant files."""

from pathlib import Path
import hashlib

import jax
import numpy as np
import zstandard


root = Path.home() / "bishe"
weights = root / "cpu-weights"
weights.mkdir(exist_ok=True)
compressed = root / "models" / "af3.bin.zst"
uncompressed = weights / "af3.bin"

if not uncompressed.exists():
    with compressed.open("rb") as source, uncompressed.open("xb") as target:
        zstandard.ZstdDecompressor().copy_stream(source, target)

w_key, b_key = jax.random.split(jax.random.PRNGKey(42))
np.save(weights / "fourier_weight.npy", np.asarray(jax.random.normal(w_key, shape=[256])))
np.save(weights / "fourier_bias.npy", np.asarray(jax.random.uniform(b_key, shape=[256])))

with uncompressed.open("rb") as source:
    digest = hashlib.file_digest(source, "sha256").hexdigest()
print(f"af3.bin size={uncompressed.stat().st_size} sha256={digest}")
print("Prepared deterministic Fourier constants from JAX PRNGKey(42).")
