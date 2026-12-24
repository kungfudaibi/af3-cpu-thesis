#!/usr/bin/env bash
set -euo pipefail

base=/data/researcher-af3-thesis-v305
track="$base/dual-research/torch"
case_id=37aa_2JO9
batch=$(cat "$track/current_results.txt")
image=$(cat "$batch/image.txt")
out="$batch/$case_id/transition-full-pair"
mkdir -p "$out"
printf '%s\n' "$image" > "$out/image.txt"

for trial in baseline packed; do
    mkdir -p "$out/$trial"
    docker ps --format '{{.Names}}' | awk '/af3-xfold|jax-research/' > "$out/$trial/concurrent_containers.txt"
    date -Iseconds > "$out/$trial/started_at.txt"
    docker run --rm --network=none --cpuset-cpus=0-9 --cpuset-mems=0 --memory=24g \
        --name "af3-xfold-2jo9-transition-$trial" \
        --env OMP_NUM_THREADS=10 --env MKL_NUM_THREADS=10 --env OPENBLAS_NUM_THREADS=10 \
        --mount "type=bind,src=$base/inputs,dst=/inputs,readonly" \
        --mount "type=bind,src=$track/weights,dst=/weights,readonly" \
        --mount "type=bind,src=$track/context/run_transition_candidate.py,dst=/opt/experiment/run_transition_candidate.py,readonly" \
        --mount "type=bind,src=$track/context/verify_transition_pair.py,dst=/opt/experiment/verify_transition_pair.py,readonly" \
        --mount "type=bind,src=$out,dst=/pair" \
        --entrypoint /bin/bash "$image" -ec '
            py=/opt/xfold-venv/bin/python
            "$py" /opt/experiment/prepare_research_data.py link
            runner=run_xfold_research.py
            if [[ "$1" == packed ]]; then
                runner=run_transition_candidate.py
            fi
            "$py" -u "/opt/experiment/$runner" baseline "/pair/$1/metrics" \
                --json_path="/inputs/$2.json" --model_dir=/weights --norun_data_pipeline \
                --output_dir="/pair/$1/structures" --fastnn=false --num_diffusion_samples=5
            "$py" /opt/experiment/verify_output.py "/pair/$1/structures" > "/pair/$1/verification.json"
            if [[ "$1" == packed ]]; then
                "$py" /opt/experiment/verify_transition_pair.py /pair/baseline/structures \
                    /pair/packed/structures /pair/packed/metrics/packing.json > /pair/comparison.json
            fi
        ' _ "$trial" "$case_id" 2>&1 | tee "$out/$trial/run.log"
    date -Iseconds > "$out/$trial/finished_at.txt"
done
