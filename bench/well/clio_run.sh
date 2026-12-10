#!/bin/bash
# usage: clio_run.sh   (re)start the private Well runtime (port 9814) and wait for it
here=$(cd "$(dirname "$0")" && pwd)
source "$here/clio_env.sh"
log=${WELL_RUNTIME_LOG:-/lus/flare/projects/IOWarp/hyoklee/well/runtime.log}
pkill -x clio_run 2>/dev/null
timeout 120 bash -c 'while pgrep -x clio_run >/dev/null; do sleep 1; done'
CTP_LOG_LEVEL=${CTP_LOG_LEVEL:-info} nohup clio_run start > "$log" 2>&1 &
timeout 120 bash -c "until grep -q 'dashboard listening' '$log'; do sleep 1; done"
echo "runtime pid $(pgrep -x clio_run) log $log"
