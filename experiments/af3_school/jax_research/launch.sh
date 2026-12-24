#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 && $# -ne 4 ]]; then
  printf 'Usage: bash %s ASSET_ROOT ATTEMPT CASE [BASELINE_OUTPUT_ROOT]\n' "$0" >&2
  exit 2
fi

assets=$(realpath -- "$1")
attempt=$2
case_id=$3
sources=$(cd -- "$(dirname -- "$0")" && pwd)
source_helper="$sources/../run_v305_1tce.py"

if [[ ! $attempt =~ ^[a-z0-9][a-z0-9-]{0,39}$ ]]; then
  printf 'Attempt must be a lowercase alphanumeric name, with optional dashes.\n' >&2
  exit 2
fi

case "$case_id" in
  2jo9) input=37aa_2JO9.json ;;
  1tce) input=107aa_1TCE.json ;;
  *) printf 'Unknown case %s\n' "$case_id" >&2; exit 2 ;;
esac

for asset in "$assets/inputs/$input" "$assets/models/af3.bin.zst" "$assets/ccd/components.cif" "$source_helper"; do
  if [[ ! -s $asset ]]; then
    printf 'Missing required input %s\n' "$asset" >&2
    exit 1
  fi
done

window_mount=()
window_args=()
if [[ $# -eq 4 ]]; then
  reference=$(realpath -- "$4")
  if [[ ! -d $reference/${input%.json} ]]; then
    printf 'Missing paired baseline result %s\n' "$reference/${input%.json}" >&2
    exit 1
  fi
  window_mount=(--mount "type=bind,src=$reference,dst=/reference,readonly")
  window_args=(--window-reference /reference)
fi

running=$(docker ps --format '{{.Names}}' | awk '/^researcher-af3-(1tce-)?jax-research-/')
if [[ -n $running ]]; then
  printf 'JAX research is already running on CPUs 0-9.\n%s\n' "$running" >&2
  exit 1
fi

image=researcher/af3-v305-cpu:78618da
docker image inspect "$image" >/dev/null
name="researcher-af3-jax-research-$attempt"
output="$assets/jax-research-$attempt"
umask 0077
mkdir -- "$output"
mkdir -- "$output/results" "$output/source"
cp -- "$sources"/{profile_entry,run_pair,audit_outputs,trace_windows,analyze_windows}.py "$source_helper" "$output/source/"
systemd-run --unit "$name" --property=UMask=0077 /usr/bin/docker run \
  --name "$name" --init --network=none --cap-drop=ALL --security-opt=no-new-privileges \
  --cpuset-cpus=0-9 --cpuset-mems=0 --memory=32g --memory-swap=32g \
  --mount "type=bind,src=$assets/inputs,dst=/inputs,readonly" \
  --mount "type=bind,src=$assets/models,dst=/models,readonly" \
  --mount "type=bind,src=$assets/ccd,dst=/ccd,readonly" \
  --mount "type=bind,src=$output/source,dst=/experiment,readonly" \
  --mount "type=bind,src=$output/results,dst=/results" \
  "${window_mount[@]}" --entrypoint /opt/af3-venv/bin/python "$image" \
  -u /experiment/run_pair.py "$case_id" "${window_args[@]}"
printf 'Result directory %s\n' "$output/results"
