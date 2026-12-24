#!/usr/bin/env bash
set -euo pipefail

base="$HOME/bishe"
name="${1:-official_v3_37aa_2jo9_msa}"
sample="${2:-37aa_2JO9}"
log="$base/logs/$name.log"
out="$base/outputs/$name"
input="$base/inputs/asc25_candidate/processed/$sample.json"

mkdir -p "$base/logs" "$base/outputs"
if [[ -e "$out" ]]; then
  echo "Output exists: $out" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=1
export JAX_PLATFORMS=cuda
if [[ "$name" == *_v100fix ]]; then
  export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_disable_hlo_passes=custom-kernel-fusion-rewriter"
else
  export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "Start: $(date -Is)"
echo "Input SHA256: $(sha256sum "$input")"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "XLA_FLAGS: $XLA_FLAGS"
timeout 1800 \
  "$base/af3-v3-py311-env/bin/python" \
  "$base/alphafold3-v3.0.0/run_alphafold.py" \
  --json_path="$input" \
  --model_dir="$base/models" \
  --output_dir="$out" \
  --norun_data_pipeline \
  --flash_attention_implementation=xla \
  2>&1 | tee "$log"
echo "End: $(date -Is)"
