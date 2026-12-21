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

## Next

The other clio-fs backends in the same build (`hash`, `shm_hash` on 3 nodes;
`single_fs`, `shm_single` on 1 node) and a larger shm cache
(`CLIO_FS_SUITE_SHM_CACHE_GB`, 8 GB by default) are not measured yet.
