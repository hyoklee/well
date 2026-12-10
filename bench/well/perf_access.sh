#!/bin/bash
# usage: perf_access.sh [reps]
# Data access for the Well key-finding analysis, without and with clio-core,
# end to end (no agent), on the test split of the five analysed datasets
# (68 files, 26.5 GB, from Hugging Face):
#   posix: fetch_ref.sh (curl, 8 files at a time) -> well_verify.py <dir> (h5py)
#   cte  : fresh runtime, empty staging cache -> clio-cae omni/the_well.omni.yaml
#          -> well_verify.py --cte
# then 5 warm repeats of each analysis. Writes results/perf_access.jsonl.
reps=${1:-3}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
S=${WELL_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/well}
PY=$S/venv/bin/python
V=$repo/src/ref/well_verify.py
out=$here/results/perf_access.jsonl
mkdir -p "$here/results" "$S/perf"
source "$here/clio_env.sh"
export CTP_LOG_LEVEL=error PYTHONPATH=$PYTHONPATH:$here
now() { date +%s.%N; }
el() { python3 -c "print(round($2-$1,3))"; }
inner() { python3 -c "import json;print(json.dumps(json.load(open('$1'))['timings']))"; }
for r in $(seq 1 "$reps"); do
  d=$S/perf/posix_$r.$(date +%s); mkdir -p "$d"
  t0=$(now); "$here/fetch_ref.sh" "$d" > "$d/fetch.log" 2>&1; t1=$(now)
  $PY "$V" "$d" > "$d/verify.json"; t2=$(now)
  echo "{\"mode\":\"posix\",\"rep\":$r,\"download_s\":$(el $t0 $t1),\"analysis_s\":$(el $t1 $t2),\"total_s\":$(el $t0 $t2),\"bytes\":$(du -sb "$d" | cut -f1),\"inner\":$(inner "$d/verify.json")}" | tee -a "$out"
  # cold clio-core: empty runtime (RAM tier) and empty CAE staging cache
  [ -d "$CAE_DATAVERSE_CACHE" ] && rm -rf "$CAE_DATAVERSE_CACHE"
  CTP_LOG_LEVEL=info WELL_RUNTIME_LOG=$S/perf/runtime_$r.log "$here/clio_run.sh" > /dev/null
  t0=$(now); (cd "$repo" && clio-cae omni/the_well.omni.yaml > "$S/perf/cae_$r.log" 2>&1); t1=$(now)
  n=$(grep -c "ingested .* objects under 'well/" "$S/perf/runtime_$r.log")
  (cd "$here" && $PY "$V" --cte > "$S/perf/cte_verify_$r.json" 2>/dev/null); t2=$(now)
  echo "{\"mode\":\"cte\",\"rep\":$r,\"ingest_s\":$(el $t0 $t1),\"transfers\":$n,\"analysis_s\":$(el $t1 $t2),\"total_s\":$(el $t0 $t2),\"inner\":$(inner "$S/perf/cte_verify_$r.json")}" | tee -a "$out"
  python3 -c "
import json
def strip(p):
    d=json.load(open(p)); d.pop('timings')
    for v in d.values(): v.pop('timings')
    return d
print('{\"mode\":\"check\",\"rep\":$r,\"identical\":%s}' % str(strip('$d/verify.json')==strip('$S/perf/cte_verify_$r.json')).lower())" | tee -a "$out"
  [ "$r" -lt "$reps" ] && rm -rf "$d"/*/   # keep only the last posix copy (26 GB each)
done
d=$(ls -d $S/perf/posix_$reps.* | tail -1)
for i in 1 2 3 4 5; do
  t0=$(now); $PY "$V" "$d" > "$S/perf/warm_posix.json"; t1=$(now)
  (cd "$here" && $PY "$V" --cte > "$S/perf/warm_cte.json" 2>/dev/null); t2=$(now)
  echo "{\"mode\":\"warm\",\"rep\":$i,\"posix_analysis_s\":$(el $t0 $t1),\"cte_analysis_s\":$(el $t1 $t2),\"posix_inner\":$(inner "$S/perf/warm_posix.json"),\"cte_inner\":$(inner "$S/perf/warm_cte.json")}" | tee -a "$out"
done
