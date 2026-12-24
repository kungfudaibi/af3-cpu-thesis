#!/usr/bin/env bash
set -euo pipefail

base="$HOME/bishe"
python=/var/tmp/researcher-af3/env/bin/python
input="$base/inputs/asc25_candidate/processed/37aa_2JO9.json"
name=xfold_cpu_recycle11_noise_2jo9_grid
log="$base/logs/$name.controller.log"

mkdir -p "$base/logs"
exec > >(tee -a "$log") 2>&1

echo "Start: $(date -Is)"
echo "Input SHA256: $(sha256sum "$input")"
for round in 1 2 3; do
  for threads in 1 2 4; do
    run="${name}_r${round}_t${threads}"
    echo "RUN_START $(date -Is) $run"
    "$python" "$base/run_xfold_cpu.py" \
      --input "$input" \
      --name "$run" \
      --threads "$threads" \
      --timeout 1800 \
      --variant xfold-cpu-recycle11-noise
    echo "RUN_END $(date -Is) $run"
  done
done
echo "Complete: $(date -Is)"
