#!/usr/bin/env bash
set -euo pipefail

root="$HOME/bishe/build-sources"
env_dir="$HOME/bishe/af3-v3-py311-env"

# Use the exact source revisions declared by AlphaFold 3 v3.0.0 while avoiding
# GitHub clone operations, which stall on these machines.
export SKBUILD_CMAKE_ARGS="-DBUILD_TESTING=OFF;-DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=$root/abseil-cpp;-DFETCHCONTENT_SOURCE_DIR_PYBIND11=$root/pybind11;-DFETCHCONTENT_SOURCE_DIR_PYBIND11_ABSEIL=$root/pybind11_abseil;-DFETCHCONTENT_SOURCE_DIR_CIFPP=$root/cifpp;-DFETCHCONTENT_SOURCE_DIR_DSSP=$root/dssp;-DFETCHCONTENT_SOURCE_DIR_LIBMCFP=$root/libmcfp;-DFETCHCONTENT_SOURCE_DIR_BOOST-RX=$root/boost-rx;-DFETCHCONTENT_SOURCE_DIR_MY-EIGEN3=$root/my-eigen3"
export CMAKE_BUILD_PARALLEL_LEVEL=4

"$HOME/.local/bin/uv" pip install \
  --python "$env_dir/bin/python" \
  --no-deps \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  "$HOME/bishe/alphafold3-v3.0.0"
