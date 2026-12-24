"""Generate xfold-specific constants and the auxiliary package's CCD cache."""

import argparse
from importlib import resources
from pathlib import Path
from shutil import copyfile

import jax
import numpy as np

from alphafold3.constants import converters


CACHE_FILES = ("ccd.pickle", "chemical_component_sets.pickle")
CACHE_DIR = Path("/weights")
PACKAGE_CACHE = resources.files(converters)


def prepare():
    from alphafold3.build_data import build_data
    import share.libcifpp

    weights_key, bias_key = jax.random.split(jax.random.PRNGKey(42))
    np.save(CACHE_DIR / "fourier_weight.npy", np.asarray(jax.random.normal(weights_key, (256,))))
    np.save(CACHE_DIR / "fourier_bias.npy", np.asarray(jax.random.uniform(bias_key, (256,))))

    cif = resources.files(share.libcifpp).joinpath("components.cif")
    if not cif.exists():
        cif.symlink_to("/ccd/components.cif")
    build_data()
    for name in CACHE_FILES:
        copyfile(PACKAGE_CACHE.joinpath(name), CACHE_DIR / name)


def link():
    for name in CACHE_FILES:
        target = CACHE_DIR / name
        if not target.is_file():
            raise FileNotFoundError(target)
        path = PACKAGE_CACHE.joinpath(name)
        path.unlink(missing_ok=True)
        path.symlink_to(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "link"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        link()
