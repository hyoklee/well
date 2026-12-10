#!/bin/bash
# usage: fetch_ref.sh <dest> [dataset ...]
# Download the test split of the analysed Well datasets from Hugging Face
# (plain curl, 8 files at a time): <dest>/<dataset>/data/test/*.hdf5 + stats.yaml.
dest=$1; shift
ds=("$@"); [ ${#ds[@]} -eq 0 ] && ds=(turbulent_radiative_layer_2D helmholtz_staircase viscoelastic_instability active_matter MHD_64)
here=$(cd "$(dirname "$0")" && pwd)
inv=${WELL_INVENTORY:-$here/results/inventory.json}
for d in "${ds[@]}"; do
  python3 -c "
import json; inv=json.load(open('$inv'))
for f in inv['$d']:
    p=f['path']
    if p.startswith('data/test/') or p in ('stats.yaml','data/stats.yaml'): print('$d', p)"
done | xargs -P 8 -n 2 sh -c 'd="'"$dest"'/$0/$1"; mkdir -p "$(dirname "$d")"; curl -s -f -L --retry 5 -o "$d" "https://huggingface.co/datasets/polymathic-ai/$0/resolve/main/$1" || echo "FAIL $0 $1"'
