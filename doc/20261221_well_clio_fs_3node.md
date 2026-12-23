# The Well on 3 Aurora nodes over clio-fs (2026-12-21)

PBS job 9245545 (`bench/well/clio_fs/well_fs.pbs`): 3 nodes, `debug-scaling`.
clio-core `well/dev-fs` (hyoklee/core) is upstream `dev` at #1626 plus the
five well CAE branches, built with `CLIO_CTE_ENABLE_FUSE_ADAPTER=ON`. clio-fs
runs with the `filesystem` backend, a RAM tier and no replication, and has
one namespace shared by all nodes. The input is the Hugging Face test split
already on /flare: 68 files, 26.5 GB.

## Why 3 nodes

The analysis (`src/ref/well_verify.py`) is serial per dataset and
compute-bound. Splitting the datasets longest-first over 3 nodes gives
{MHD_64}, {active_matter, TRL} and {viscoelastic, helmholtz}. That reaches
the floor set by MHD_64; a 4th or 5th node would sit idle.

## Results

Nodes: 3 (x4502c0s3b0n0, x4502c0s4b0n0, x4112c0s3b0n0); clio-fs RAM tier 32 GB/node, 16 runtime threads.

- clio-fs up: 15.676 s
- Stage /flare -> clio-fs: 26.53 GB in 20.051 s (1.323 GB/s aggregate; per node [17.726, 16.105, 19.241] s)
- Shared namespace: every node sees 26533552544 bytes (/flare 26533552544): ok

| nodes | mode | makespan s (per rep) | median | per-node s (last rep) | identical |
|---|---|---|---|---|---|
| 1 | flare | 267.7, 254.1 | 260.9 | [253.46] | True |
| 1 | clio_fs | 278.7, 252.4 | 265.5 | [251.784] | True |
| 2 | flare | 139.0, 129.2 | 134.1 | [114.513, 128.328] | True |
| 2 | clio_fs | 136.6, 127.4 | 132.0 | [126.704, 124.351] | True |
| 3 | flare | 104.7, 110.9 | 107.8 | [81.53, 69.307, 110.073] | True |
| 3 | clio_fs | 93.0, 95.0 | 94.0 | [85.829, 72.711, 94.451] | True |

The makespan is the wall time until the slowest node finishes. Every run's
merged output equals the single-node reference (`identical`).

- **Staging:** /flare → clio-fs runs at 1.32 GB/s aggregate (3 nodes in
  parallel). clio-fs is up and holds the 26.5 GB in about 36 s, and every
  node sees all of it.
- **3 nodes:** clio-fs finishes in 94 s (median), against 108 s for /flare,
  13% faster. Both are compute-bound. The difference is the slowest node's
  Lustre reads: 15–16 s on the viscoelastic + helmholtz node.
- **1–2 nodes:** the two are equal within noise. On 1 node, clio-fs read
  time is 57 s in the first repetition, because two thirds of the data sits
  in the other nodes' RAM tiers. It is 32 s in the second.
- **Scaling, 1 → 3 nodes:** 2.4× from /flare and 2.8× from clio-fs. The
  ideal is 3.1× (MHD_64 is ~85 s of the 260 s on a compute node).
- A compute node runs the serial analysis ~15% slower than the login node
  (254 s against 219 s on 2026-12-10).

## clio-fs backends (2026-12-23)

The same build has five clio-fs backends:
- `filesystem`, measured above;
- `hash`: hash_fs, with metadata hash-sharded across nodes and served by
  the low-level FUSE backend;
- `shm_hash`: hash_fs with its file data passing through the
  shared-memory write-through cache;
- `single_fs` and `shm_single`: the namespace lives in one node's FUSE
  daemon, so they run on 1 node only.

Each backend is deployed, staged, timed once and torn down in turn
(`--plan`, `bench/well/clio_fs/run_well_fs.py`).

### Job 9251777: 3 nodes, shared-namespace backends

Nodes: 3 (x4501c2s0b0n0, x4501c2s1b0n0, x4501c2s2b0n0); clio-fs RAM tier 32 GB/node, 16 runtime threads, shm cache 8 GB.

| backend | nodes | up s | stage s | stage GB/s | namespace |
|---|---|---|---|---|---|
| filesystem | 3 | 12.776 | 18.804 | 1.411 | ok |
| hash | 3 | 11.304 | 23.166 | 1.145 | ok |
| shm_hash | 3 | 9.648 | 14.492 | 1.831 | ok |
| single_fs | 1 | 9.775 | 36.497 | 0.0 | ok |
| shm_single | 1 | 9.703 | 27.339 | 0.0 | ok |

| nodes | backend | makespan s (per rep) | median | per-node s (last rep) | read s per node (last rep) | identical |
|---|---|---|---|---|---|---|
| 1 | flare | 286.5 | 286.5 | [285.589] | [35.835] | True |
| 1 | hash | 249.7 | 249.7 | [249.196] | [28.85] | True |
| 1 | shm_hash | 257.2 | 257.2 | [256.61] | [35.505] | True |
| 2 | hash | 128.4 | 128.4 | [127.847, 127.413] | [17.114, 15.543] | True |
| 2 | shm_hash | 130.0 | 130.0 | [128.652, 129.273] | [18.565, 15.902] | True |
| 3 | flare | 125.6 | 125.6 | [81.423, 124.587, 121.444] | [3.083, 21.892, 11.779] | True |
| 3 | filesystem | 93.0 | 93.0 | [84.104, 70.619, 92.419] | [5.51, 4.676, 14.667] | True |
| 3 | hash | 92.3 | 92.3 | [87.073, 74.355, 91.534] | [8.396, 8.327, 13.426] | True |
| 3 | shm_hash | 92.4 | 92.4 | [88.337, 74.36, 91.585] | [9.184, 8.121, 13.638] | True |

`single_fs` and `shm_single` failed here. On one node, the 26.5 GB filled
the 32 GB RAM tier (the runtime log shows "ExtendBlob: out of space"), so
they were rerun with 64 GB.

### Job 9251971: 1 node, single-node backends (64 GB RAM tier)

Nodes: 1 (x4311c0s6b0n0); clio-fs RAM tier 64 GB/node, 16 runtime threads, shm cache 8 GB.

| backend | nodes | up s | stage s | stage GB/s | namespace |
|---|---|---|---|---|---|
| single_fs | 1 | 9.866 | 32.218 | 0.824 | ok |
| shm_single | 1 | 9.598 | 27.056 | 0.981 | ok |

| nodes | backend | makespan s (per rep) | median | per-node s (last rep) | read s per node (last rep) | identical |
|---|---|---|---|---|---|---|
| 1 | flare | 263.1 | 263.1 | [262.155] | [28.587] | True |
| 1 | single_fs | 227.4 | 227.4 | [226.777] | [9.714] | True |
| 1 | shm_single | 230.4 | 230.4 | [229.761] | [9.476] | True |

### What the backends change

- **Staging is where they differ.** `shm_hash` stages 26.5 GB in 14.5 s
  (1.83 GB/s, 3 nodes). That is 30% faster than `filesystem` (1.41 GB/s)
  and 60% faster than `hash` (1.15 GB/s). On one node, `shm_single`
  (0.98 GB/s) beats `single_fs` (0.82 GB/s).
- **The 3-node analysis does not depend on the backend:** 92.3–93.0 s for
  all three, because the analysis is compute-bound. On this allocation
  /flare took 125.6 s: Lustre reads were slow on two of the nodes (22 s and
  12 s, against 3 s on the third), so clio-fs is 26% faster here. Each
  configuration ran once, so differences of 1–2% are noise.
- **On one node, `single_fs` gives the fastest reads:** 9.7 s, against
  28.6 s from /flare on the same node. Its analysis takes 227 s, against
  263 s from /flare, 14% faster. `hash` on 1 of 3 nodes (250 s, read 29 s)
  pays for remote reads, because two thirds of the data sits on the other
  nodes.
- **Capacity:** `single_fs` / `shm_single` need more than 1.2× the data
  size in the RAM tier. 26.5 GB did not fit in 32 GB, but did in 64 GB.
  This was not investigated further.

## Next

- A larger shm cache (`CLIO_FS_SUITE_SHM_CACHE_GB`, 8 GB by default).
- Repetitions of the backend sweep; each configuration ran only once.
- Why `single_fs` needs more than 32 GB of RAM tier for 26.5 GB.
