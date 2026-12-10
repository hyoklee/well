#!/bin/bash
# usage: run_agent_well.sh <model> <cte|posix> [cluster]
# CLIO Agent (clio-agent develop, unattended `clio-agent -q --workspace`,
# ~/.local/share/clio-dev) on an ALCF inference model identifies and verifies
# the Well paper's key findings from the test split of five Well datasets:
#   cte   - the data is read from clio-core (runtime on port 9814, ingested by
#           `clio-cae omni/the_well.omni.yaml`) through cte_read.py;
#   posix - the HDF5 files, hard-linked into the workspace (read-only).
# Both modes also get paper.txt and hf_inventory.json (the HF file listing).
# cluster: tara (default), minerva or metis. Same harness as ~/jerk bench/jerk.
# Everything (workspaces, agent homes) lives on /lus/flare.
ulimit -c 0
m=$1; mode=$2; cluster=${3:-tara}
case $mode in cte|posix) ;; *) echo "mode must be cte or posix" >&2; exit 2;; esac
tag=${mode}_${cluster}_${m//\//_}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
S=${WELL_SCRATCH:-/lus/flare/projects/IOWarp/hyoklee/well}
R=${WELL_RUN_ROOT:-$S/agent_runs}
export CLIO_PREFIX=${CLIO_DEV_PREFIX:-$HOME/.local/share/clio-dev}
# One agent home per run, on Lustre: /home hits EDQUOT and the server then
# comes up with "no model provider".
export CLIO_AGENT_HOME=${WELL_AGENT_HOMES:-$S/agent_homes}/$tag
V=$CLIO_PREFIX/clio-agent/.venv
w=$R/$tag
[ -e "$w" ] && { mkdir -p "$S/old_agent_runs"; mv "$w" "$S/old_agent_runs/$tag.$(date +%s)"; }
[ -e "$CLIO_AGENT_HOME" ] && mv "$CLIO_AGENT_HOME" "$CLIO_AGENT_HOME.old.$(date +%s)"
mkdir -p "$w" "$CLIO_AGENT_HOME" "$R/_hooks"
cp "$here/deliverables_stop_hook.py" "$R/_hooks/"
cp "$here/prompt_$mode.txt" "$w/prompt.txt"
pdftotext -layout "$repo/doc/well.pdf" "$w/paper.txt"
cp "$here/results/inventory.json" "$w/hf_inventory.json"
if [ "$mode" = cte ]; then
  cp "$here/cte_read.py" "$here/clio_well.yaml" "$w/"
  cp "$repo/omni/the_well.omni.yaml" "$w/omni.yaml"
  sed "s|^export CLIO_SERVER_CONF=.*|export CLIO_SERVER_CONF=$w/clio_well.yaml|; /CAE_DATAVERSE_CACHE/d" \
    "$here/clio_env.sh" > "$w/clio_env.sh"
else
  # Hard links into the run (same Lustre project): no 26 GB copy per run, and
  # the reference directory itself stays locked.
  mkdir -p "$w/data" && cp -al "$S/ref/." "$w/data/"
fi
# Lock every answer and every other copy of the data while the agent works
# (agents walk up from their workspace). Restored on exit.
locked=()
for p in "$repo"/{src,doc,wiki,omni/make_omni.py} \
         "$here"/{results,agent_runs,perf_access.sh,perf_ingest.sh,score_agents.py,summarize.py,fetch_ref.sh} \
         "$S"/{ref,perf,perf_ingest,dvcache,old_agent_runs,test_omni,build_pf.log} "$S"/*.json "$S"/*.log \
         "${WELL_AGENT_HOMES:-$S/agent_homes}"/* "$HOME/.clio/cae_dataverse" \
         /lus/flare/projects/IOWarp/hyoklee/jerk /tmp/claude-36126/s "$R"/*/ $WELL_LOCK; do
  p=${p%/}
  [ "$p" = "$S/sweep.log" ] && continue
  [ -e "$p" ] && [ "$p" != "$w" ] && [ "$p" != "$CLIO_AGENT_HOME" ] && [ "$p" != "$R/_hooks" ] \
    && [ "$(stat -c %a "$p")" != 0 ] || continue
  locked+=("$p:$(stat -c %a "$p")"); chmod 000 "$p"
done
unlock() { for e in "${locked[@]}"; do chmod "${e##*:}" "${e%:*}"; done; }
trap unlock EXIT
(
  # Context window and output cap from the ALCF model table (2026-12-10).
  case $cluster:$m in
    *:openai/gpt-oss-20b) ctx=65536; maxt=16384;;
    tara:openai/gpt-oss-120b|metis:gpt-oss-120b) ctx=131072; maxt=32768;;
    *:google/gemma-4-31B-it-262k|metis:gemma-4-31B-it) ctx=262144; maxt=32768;;
    metis:Mistral-Large-3-675B-Instruct-2512) ctx=32768; maxt=8192;;
    *) ctx=1000000; maxt=32768;;
  esac
  export ALCF_INFERENCE_TOKEN=$("$V/bin/python" -c \
    "from clio_agent.providers import argonne_auth as a; print(a.get_access_token(allow_interactive=False))")
  export CLIO_LM_PROVIDER=argonne_metis
  export CLIO_LM_API_BASE=https://inference-api.alcf.anl.gov/resource_server/$cluster/api/v1
  export CLIO_LM_MODEL=$m CLIO_LM_CONTEXT_WINDOW=$ctx CLIO_LM_MAX_TOKENS=$maxt
  export CLIO_ALLOWED_ROOTS="$R:/tmp" CLIO_NO_UPDATE_CHECK=1
  export CLIO_SHELL_MAX_TIMEOUT_S=${CLIO_SHELL_MAX_TIMEOUT_S:-600}
  case $m in nemotron-35*) export CLIO_LM_MAX_REQUEST_IMAGES=${CLIO_LM_MAX_REQUEST_IMAGES:-1};; esac
  cat > "$CLIO_AGENT_HOME/well_hooks.json" <<EOF
{"hooks": [{"id": "well-deliverables", "on": ["Stop"],
  "run": {"type": "command", "command": "/usr/bin/python3", "args": ["$R/_hooks/deliverables_stop_hook.py", "$w", "verify.py", "answer.md"]},
  "timeoutMs": 10000, "loopLimit": 3}]}
EOF
  export CLIO_HOOKS_CONFIG=$CLIO_AGENT_HOME/well_hooks.json
  "$CLIO_PREFIX/clio" stop >/dev/null 2>&1; "$CLIO_PREFIX/clio" start > "$w/server_start.log" 2>&1
  timeout 300 bash -c 'until curl --noproxy "*" -s -m 3 http://127.0.0.1:17800/v1/health | grep -q "\"readiness\":\"ready\""; do sleep 3; done'
  if [ "$mode" = cte ]; then
    # Pre-flight: the Well runtime must still hold the ingested objects.
    n=$( cd "$w" && source ./clio_env.sh && CTP_LOG_LEVEL=error PYTHONPATH=$PYTHONPATH:$w timeout 120 \
         "$S/venv/bin/python" -c "import cte_read as cr; print(len(cr.manifest()))" 2>/dev/null | tail -1 )
    echo "preflight: $n manifest rows" | tee "$w/preflight.txt"
    [ "$n" = "${WELL_EXPECT_ROWS:-68}" ] || { echo '{"model":"'$m'","mode":"'$mode'","cluster":"'$cluster'","rc":99,"error":"preflight"}' > "$w/meta.json"; exit 99; }
  fi
  cd "$w"; start=$(date +%s)
  timeout "${WELL_TIMEOUT:-2700}" "$V/bin/clio-agent" -q "$(cat prompt.txt)" --json --workspace "$w" --port 17800 \
    > "$w/out.json" 2> "$w/stderr.log"
  rc=$?
  "$CLIO_PREFIX/clio" stop >/dev/null 2>&1  # a timed-out turn keeps running in the server
  echo "{\"model\":\"$m\",\"mode\":\"$mode\",\"cluster\":\"$cluster\",\"rc\":$rc,\"wall_s\":$(( $(date +%s)-start ))}" > "$w/meta.json"
  cat "$w/meta.json" )
