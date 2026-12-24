#!/usr/bin/env bash
set -euo pipefail

root="$HOME/bishe/build-sources"
env_dir="/var/tmp/researcher-af3/env"
aux_dir="$HOME/bishe/af3-aux-cpu"

# This changes only when the Triton module is imported. CPU calculations are
# unchanged; the original fork is preserved in its source tarball.
cp "$HOME/bishe/attention_cpu_compat.py" \
  "$aux_dir/src/alphafold3/jax/attention/attention.py"

export SKBUILD_CMAKE_ARGS="-DBUILD_TESTING=OFF;-DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=$root/abseil-cpp;-DFETCHCONTENT_SOURCE_DIR_PYBIND11=$root/pybind11;-DFETCHCONTENT_SOURCE_DIR_PYBIND11_ABSEIL=$root/pybind11_abseil;-DFETCHCONTENT_SOURCE_DIR_CIFPP=$root/cifpp;-DFETCHCONTENT_SOURCE_DIR_DSSP=$root/dssp;-DFETCHCONTENT_SOURCE_DIR_LIBMCFP=$root/libmcfp;-DFETCHCONTENT_SOURCE_DIR_BOOST-RX=$root/boost-rx;-DFETCHCONTENT_SOURCE_DIR_MY-EIGEN3=$root/my-eigen3"
export CMAKE_BUILD_PARALLEL_LEVEL=4
export UV_CACHE_DIR=/var/tmp/researcher-af3/uv-cache

uv="$HOME/.local/bin/uv"
"$uv" pip install --python "$env_dir/bin/python" --no-deps \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple "$aux_dir"
"$uv" pip install --python "$env_dir/bin/python" --no-deps \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple "$HOME/bishe/xfold-cpu"
