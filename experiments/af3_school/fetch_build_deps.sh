#!/usr/bin/env bash
set -euo pipefail

root="$HOME/bishe/build-sources"
mkdir -p "$root"

fetch_commit() {
  local name="$1" owner="$2" repo="$3" commit="$4"
  local archive="$root/${name}-${commit}.tar.gz"
  local source="$root/$name"
  if [[ ! -f "$source/CMakeLists.txt" ]]; then
    mkdir -p "$source"
    curl -fsSL --retry 3 --connect-timeout 10 \
      "https://codeload.github.com/${owner}/${repo}/tar.gz/${commit}" \
      -o "$archive"
    tar -xzf "$archive" -C "$source" --strip-components=1
  fi
  sha256sum "$archive"
}

fetch_commit abseil-cpp abseil abseil-cpp d7aaad83b488fd62bd51c81ecf16cd938532cc0a
fetch_commit pybind11 pybind pybind11 2e0815278cb899b20870a67ca8205996ef47e70f
fetch_commit pybind11_abseil pybind pybind11_abseil bddf30141f9fec8e577f515313caec45f559d319
fetch_commit cifpp pdb-redo libcifpp ac98531a2fc8daf21131faa0c3d73766efa46180
fetch_commit dssp PDB-REDO dssp 57560472b4260dc41f457706bc45fc6ef0bc0f10
fetch_commit libmcfp mhekkel libmcfp v1.3.1
fetch_commit boost-rx boostorg regex boost-1.83.0

eigen_archive="$root/my-eigen3-3.4.0.tar.bz2"
eigen_source="$root/my-eigen3"
if [[ ! -f "$eigen_source/Eigen/Core" ]]; then
  mkdir -p "$eigen_source"
  curl -fsSL --retry 3 --connect-timeout 10 \
    https://ftp.kaist.ac.kr/macports/distfiles/eigen3/eigen-3.4.0.tar.bz2 \
    -o "$eigen_archive"
  tar -xjf "$eigen_archive" -C "$eigen_source" --strip-components=1
fi
sha256sum "$eigen_archive"
