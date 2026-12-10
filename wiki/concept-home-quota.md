# Concept: keep bulk data off /home (quota)

**2026-12-10, what happened.** Writes to `~/well` failed with `EDQUOT` even
though the user total was 123 of 150 GB.
- Several `/home` OSTs were at their per-OST quota grant (`lfs quota -v`
  shows `*`).
- The cause was **core dumps**: two 19 GB `core.*` in `bench/well` from
  Python clients that segfaulted (a `cte.Tag` before `connect()`), plus six
  12–26 GB cores left in `~/clio-core.dev.wrk/build-abi` by earlier test
  crashes. A clio client's core includes the runtime's shared-memory mapping.

**Cleanup.**
- Deleted: all core dumps; the stale `~/clio-core.dev.wrk/{build,build-abi,
  build_s3,install_s3}` trees (from the merged `fix/chimod-abi-check`
  branch); `~/.clio/{cae_dataverse,bdev_perf,cte_disk_tier.dat_node0}`; and
  `~/.cache/{uv,clio-kit,vcpkg,node-gyp,node}`.
- Usage went from 123 GB to 96 GB.

**Rules now.**
- `ulimit -c 0` in [../bench/well/clio_env.sh](../bench/well/clio_env.sh),
  in `run_agent_well.sh`, and in the scorer's re-runs.
- On `/lus/flare/projects/IOWarp/hyoklee/well`:
  - builds (`build-well`), ccache, the venv;
  - the CAE staging cache (`dvcache`);
  - reference data (`ref/`), perf copies, agent workspaces and agent homes.
- `/home` holds only the git repo and sources.
