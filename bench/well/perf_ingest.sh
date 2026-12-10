#!/bin/bash
# usage: perf_ingest.sh [reps]
# Getting the 68 test-split files (26.5 GB) from Hugging Face, cold each time:
#   curl      fetch_ref.sh (curl, 8 files at a time) to Lustre
#   cae_seq   fresh runtime + empty staging cache, clio-cae with
#             CAE_OMNI_PREFETCH_JOBS=1 (ParseOmni fetches one file at a time)
#   cae_pf    the same with the parallel prefetch (CAE_OMNI_PREFETCH_JOBS=8)
# The order rotates per rep so CDN warm-up does not favour one mode.
# Appends to results/perf_ingest.jsonl. The runtime is left up holding the data.
ulimit -c 0
reps=${1:-3}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
S=${WELL_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/well}
out=$here/results/perf_ingest.jsonl
mkdir -p "$S/perf_ingest"
source "$here/clio_env.sh"
now() { date +%s.%N; }
el() { python3 -c "print(round($2-$1,3))"; }
run_curl() {
  d=$S/perf_ingest/curl_$1; rm -rf "$d"; mkdir -p "$d"
  t0=$(now); "$here/fetch_ref.sh" "$d" > "$d.log" 2>&1; t1=$(now)
  echo "{\"mode\":\"curl\",\"rep\":$1,\"get_s\":$(el $t0 $t1),\"bytes\":$(du -sb "$d" | cut -f1)}" | tee -a "$out"
  rm -rf "$d"
}
run_cae() {  # rep mode jobs
  rm -rf "$CAE_DATAVERSE_CACHE"
  log=$S/perf_ingest/runtime_$2_$1.log
  CAE_OMNI_PREFETCH_JOBS=$3 CTP_LOG_LEVEL=info WELL_RUNTIME_LOG=$log "$here/clio_run.sh" > /dev/null
  t0=$(now); (cd "$repo" && CTP_LOG_LEVEL=error clio-cae omni/the_well.omni.yaml > "$S/perf_ingest/cae_$2_$1.log" 2>&1); t1=$(now)
  n=$(grep -c "ingested .* objects under 'well/" "$log")
  pf=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -o "prefetched [0-9]* of [0-9]* web sources with [0-9]* jobs in [0-9.]* s" | head -1)
  echo "{\"mode\":\"$2\",\"rep\":$1,\"get_s\":$(el $t0 $t1),\"transfers\":$n,\"prefetch\":\"$pf\"}" | tee -a "$out"
}
for r in $(seq 1 "$reps"); do
  case $(( r % 3 )) in
    1) run_curl $r; run_cae $r cae_seq 1; run_cae $r cae_pf 8;;
    2) run_cae $r cae_pf 8; run_curl $r; run_cae $r cae_seq 1;;
    0) run_cae $r cae_seq 1; run_cae $r cae_pf 8; run_curl $r;;
  esac
done
