# source me: clio-core dev + fix/cae-hdf5-strings, built at
# /lus/flare/projects/IOWarp/hyoklee/well/build-well from ~/clio-core.dev.wrk
B=${CLIO_CORE_BIN:-/lus/flare/projects/IOWarp/hyoklee/well/build-well/bin}
export LD_LIBRARY_PATH=$B:/opt/aurora/26.181.0/oneapi/compiler/latest/lib:/home/hyoklee/miniconda3/envs/iowarp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$B:$PATH
export PYTHONPATH=$B
export CLIO_SERVER_CONF=${CLIO_SERVER_CONF:-$HOME/well/bench/well/clio_well.yaml}
export CAE_DATAVERSE_CACHE=${CAE_DATAVERSE_CACHE:-/lus/flare/projects/IOWarp/hyoklee/well/dvcache}
# Hugging Face's CDN serves ~15 MB/s per connection: smaller parts and more
# streams per file (the runtime does the fetches, so start it with these set).
export CAE_HTTP_PART_MB=${CAE_HTTP_PART_MB:-16}
export CAE_HTTP_STREAMS=${CAE_HTTP_STREAMS:-32}
export CAE_HTTP_PROGRESS_S=${CAE_HTTP_PROGRESS_S:-0}
# No core dumps: a crashed client dumps the runtime's shared memory (12-26 GB)
# into the working directory, which on /home exceeds the quota.
ulimit -c 0
