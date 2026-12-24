#!/usr/bin/env bash
set -euo pipefail

base=/data/researcher-af3-thesis-v305
track="$base/dual-research/torch"
runtime=researcher/af3-xfold-runtime:torch251cpu
aux=researcher/af3-xfold-aux:396a05c
image=researcher/af3-xfold-research:e53d831-cpu
out="$track/results/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
printf '%s\n' "$out" > "$track/current_results.txt"

docker_args=(
    --rm --network=none --cpuset-cpus=10-19 --cpuset-mems=0 --memory=24g
    --env OMP_NUM_THREADS=10 --env MKL_NUM_THREADS=10
    --env OPENBLAS_NUM_THREADS=10 --env JAX_PLATFORMS=cpu
    --env CUDA_VISIBLE_DEVICES=-1 --env HIP_VISIBLE_DEVICES=-1
)
py=/opt/xfold-venv/bin/python

for attempt in $(seq 1 90); do
    if docker image inspect "$aux" "$runtime" > /dev/null 2>&1; then
        break
    fi
    if systemctl is-failed --quiet researcher-af3-xfold-runtime ||
       systemctl is-failed --quiet researcher-af3-xfold-aux; then
        echo "An image prerequisite failed. See the runtime and aux journals."
        exit 1
    fi
    sleep 10
done
docker image inspect "$aux" "$runtime" > /dev/null
docker build --file "$track/context/Dockerfile.research" --tag "$image" "$track/context" |
    tee "$out/build.log"
docker image inspect --format '{{.Id}}' "$image" > "$out/image.txt"

if [[ ! -s "$track/weights/ccd.pickle" || ! -s "$track/weights/fourier_weight.npy" ||
      ! -s "$track/weights/chemical_component_sets.pickle" || ! -s "$track/weights/fourier_bias.npy" ]]; then
    echo "Preparing read-only inference assets"
    docker run "${docker_args[@]}" --name af3-xfold-research-assets \
        --mount "type=bind,src=$base/ccd,dst=/ccd,readonly" \
        --mount "type=bind,src=$track/weights,dst=/weights" \
        --entrypoint "$py" "$image" -u /opt/experiment/prepare_research_data.py prepare 2>&1 |
        tee "$out/prepare.log"
fi

run_trial() {
    local case_id=$1
    local mode=$2
    local label=$3
    local dir="$out/$case_id/$label"
    mkdir -p "$dir"
    printf '%s %s %s\n' "$(date --iso-8601=seconds)" "$case_id" "$label" | tee -a "$out/started.txt"
    docker run "${docker_args[@]}" --name "af3-xfold-$case_id-$label" \
        --mount "type=bind,src=$base/inputs,dst=/inputs,readonly" \
        --mount "type=bind,src=$track/weights,dst=/weights,readonly" \
        --mount "type=bind,src=$out,dst=/results" \
        --entrypoint /bin/bash "$image" -ec '
            py=/opt/xfold-venv/bin/python
            "$py" /opt/experiment/prepare_research_data.py link
            "$py" -u /opt/experiment/run_xfold_research.py "$1" "/results/$2/$3/metrics" \
                --json_path="/inputs/$2.json" --model_dir=/weights --norun_data_pipeline \
                --output_dir="/results/$2/$3/structures" --fastnn=false --num_diffusion_samples=5
            verification=()
            if [[ "$3" != baseline ]]; then
                verification=(--baseline "/results/$2/baseline/structures")
            fi
            "$py" /opt/experiment/verify_output.py "/results/$2/$3/structures" "${verification[@]}" \
                > "/results/$2/$3/verification.json"
        ' _ "$mode" "$case_id" "$label" 2>&1 | tee "$dir/run.log"
    printf '%s %s %s\n' "$(date --iso-8601=seconds)" "$case_id" "$label" | tee -a "$out/finished.txt"
}

run_trial 37aa_2JO9 baseline baseline
run_trial 37aa_2JO9 stages stages
run_trial 107aa_1TCE baseline baseline
run_trial 37aa_2JO9 operators operators
run_trial 107aa_1TCE stages stages
run_trial 107aa_1TCE operators operators
