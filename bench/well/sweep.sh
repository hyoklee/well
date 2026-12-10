#!/bin/bash
# usage: sweep.sh [cluster:model ...]
# Every ALCF chat model the MM-CleanJerk sweep used (~/jerk: Tara's 11 and
# Minerva's mistral-large-4-nvfp4) plus Metis's three chat models (new to this
# benchmark; list-endpoints and docs.alcf.anl.gov checked 2026-12-10), in both
# modes, one run at a time (each run locks all the others). Skips runs that
# already have a meta.json.
here=$(cd "$(dirname "$0")" && pwd)
S=${WELL_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/well}
R=${WELL_RUN_ROOT:-$S/agent_runs}
models=("$@")
[ ${#models[@]} -eq 0 ] && models=(
  tara:mistral-large-4 tara:muse-spark-bf16 tara:nemotron-35-super-vl tara:beam-1.0-fp8
  tara:nemotron-3-ultra tara:google/gemma-4-31B-it-262k tara:openai/gpt-oss-120b
  tara:openai/gpt-oss-20b tara:inkling-2-small tara:inkling-bf16 tara:ergo
  minerva:mistral-large-4-nvfp4
  metis:Mistral-Large-3-675B-Instruct-2512 metis:gemma-4-31B-it metis:gpt-oss-120b)
for cm in "${models[@]}"; do
  c=${cm%%:*}; m=${cm#*:}
  for mode in cte posix; do
    tag=${mode}_${c}_${m//\//_}
    [ -f "$R/$tag/meta.json" ] && { echo "skip $tag"; continue; }
    echo "$(date '+%F %T') start $tag"
    "$here/run_agent_well.sh" "$m" "$mode" "$c" 2>&1 | tail -1
  done
done
echo "$(date '+%F %T') sweep done"
