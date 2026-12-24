#!/usr/bin/env bash
set -euo pipefail

cd /opt/dep-archives
sha256sum -c SHA256SUMS

deps=/opt/dep-sources
args=(-DBUILD_TESTING=OFF -DCIFPP_DOWNLOAD_CCD=OFF)
for name in abseil-cpp pybind11 pybind11_abseil cifpp dssp libmcfp boost-rx my-eigen3; do
    mkdir -p "$deps/$name"
    tar -xf "$name.tar.gz" -C "$deps/$name" --strip-components=1
    args+=("-DFETCHCONTENT_SOURCE_DIR_${name^^}=$deps/$name")
done
export SKBUILD_CMAKE_ARGS
SKBUILD_CMAKE_ARGS="$(IFS=';'; printf '%s' "${args[*]}")"
export CMAKE_BUILD_PARALLEL_LEVEL=4
uv pip install --python /opt/xfold-aux-venv/bin/python --no-deps /opt/aux
