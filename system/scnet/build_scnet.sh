#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p assets
tar xzf setup-assets.tar.gz -C assets
tar xzf 583.tgz
tar xzf assets/cases.tar.gz processed/37aa_2JO9.json
echo "20c6c8d7bb3b897476299445cf757567b249c3663e9d8848a54acef942617e59  processed/583aa_1CF3.json" | sha256sum -c
export TMPDIR=$(mktemp -d /tmp/xfold-build.XXXXXXXX)
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export XDG_CACHE_HOME=$PWD/cache

status() { printf '%s %s\n' "$(date -Is)" "$1" | tee status.txt; }
trap 'status "failed (exit $?)"' ERR
py="$PWD/.venv/bin/python"
cpus=0-7
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10
status unpacking_sources
mkdir -p src/xfold src/aux src/deps weights results
(
    cd assets
    echo "c513a8c10cedf5fd0d6fe97d5010b71a5842315374ce86348d3aae972dab7932  xfold.tar.gz" | sha256sum -c
    echo "7d78bdb65a48a0c238d8acd86d3af4ee7051611d2e3c9853beF225AD1A374E93  aux.tar.gz" | sha256sum -c
)
tar -xzf assets/xfold.tar.gz --strip-components=1 -C src/xfold
tar -xzf assets/aux.tar.gz --strip-components=1 -C src/aux
"$py" - <<'PATCH'
from pathlib import Path
from shutil import copyfile

def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Expected one match in {path}: {old!r}")
    path.write_text(text.replace(old, new, 1))

model = Path("src/xfold/xfold/alphafold3.py")
replace(model, "range(self.num_recycles):", "range(self.num_recycles + 1):")
replace(model, "        noise = noise_scale\n", "")
glu = Path("src/xfold/xfold/fastnn/gated_linear_unit.py")
replace(glu, "@triton.autotune(\n    configs=get_cuda_autotune_config(),\n    key=['M', 'N', 'K'],\n)\n", "")
replace(glu, "def gated_linear_unit_triton(x, weight):", """_autotuned_glu_kernel = None


def gated_linear_unit_triton(x, weight):
    global _autotuned_glu_kernel
    if _autotuned_glu_kernel is None:
        _autotuned_glu_kernel = triton.autotune(
            configs=get_cuda_autotune_config(), key=['M', 'N', 'K']
        )(_glu_kernel)""")
replace(glu, "    _glu_kernel[grid](", "    _autotuned_glu_kernel[grid](")
copyfile("assets/attention_cpu_compat.py", "src/aux/src/alphafold3/jax/attention/attention.py")
runner = Path("assets/run_xfold_research.py")
replace(runner, '    sys.path.insert(0, "/opt/xfold")\n    cli = "/opt/xfold/run_alphafold.py"', '''    xfold = Path(__file__).resolve().parents[1] / "src" / "xfold"
    sys.path.insert(0, str(xfold))
    cli = str(xfold / "run_alphafold.py")''')
PATCH
status building_x86_extensions
(cd assets/archives && tr -d "\r" < SHA256SUMS | sha256sum -c)
cmake_args=(-DBUILD_TESTING=OFF -DCIFPP_DOWNLOAD_CCD=OFF)
for name in abseil-cpp pybind11 pybind11_abseil cifpp dssp libmcfp boost-rx my-eigen3; do
    mkdir -p "src/deps/$name"
    tar -xf "assets/archives/$name.tar.gz" -C "src/deps/$name" --strip-components=1
    cmake_args+=("-DFETCHCONTENT_SOURCE_DIR_${name^^}=$PWD/src/deps/$name")
done
SKBUILD_CMAKE_ARGS="$(IFS=';'; printf '%s' "${cmake_args[*]}")" CMAKE_BUILD_PARALLEL_LEVEL=8 \
    "$py" -m pip install --no-deps --no-build-isolation ./src/aux
export PYTHONPATH="$PWD/src/xfold"
status preparing_ccd
site=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
mkdir -p "$site/share/libcifpp"
touch "$site/share/libcifpp/__init__.py"
cp src/deps/cifpp/rsrc/*.dic "$site/share/libcifpp/"
gzip -dc assets/components.cif.gz > components.cif.partial
printf '%s  %s\n' 67f59910f76c31d43e877a671a19dcd761acb0793020b2b91ace770276f1f4fe components.cif.partial | sha256sum -c
mv components.cif.partial components.cif
ln -sfn "$PWD/components.cif" "$site/share/libcifpp/components.cif"
taskset -c "$cpus" "$py" -c 'import torch, jax, alphafold3.cpp; from xfold.alphafold3 import AlphaFold3; print("PyTorch", torch.__version__, "JAX", jax.__version__, jax.devices()); assert not torch.cuda.is_available()'
taskset -c "$cpus" .venv/bin/build_data

status preparing_constants
taskset -c "$cpus" "$py" - <<'PY'
import jax, numpy as np
wk,bk=jax.random.split(jax.random.PRNGKey(42))
np.save("weights/fourier_weight.npy", np.asarray(jax.random.normal(wk,(256,))))
np.save("weights/fourier_bias.npy", np.asarray(jax.random.uniform(bk,(256,))))
PY
"$py" -m pip freeze > requirements-resolved.txt
status runtime_ready
