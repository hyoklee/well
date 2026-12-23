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

### Single-run reading (superseded)

The single runs above suggested that clio-fs beats /flare by 26% on 3 nodes
and 14% on 1 node, and that `shm_hash` stages fastest. The repeats below
show that those gaps came from comparing a **cold** /flare read with
clio-fs. They are not a property of the backends.

## Repeats (2026-12-23)

Each job interleaves the sources in rounds: /flare, then each backend. Every
backend is redeployed and restaged each round, so node or Lustre drift hits
all of them alike.

### Job 9253694: 3 nodes, 4 rounds

Nodes: 3 (x4710c5s6b0n0, x4710c5s7b0n0, x4710c7s0b0n0); clio-fs RAM tier 32 GB/node, 16 runtime threads, shm cache 8 GB.

| backend | nodes | deployments | up s | stage s | stage GB/s (each) | median GB/s | namespace |
|---|---|---|---|---|---|---|---|
| filesystem | 3 | 4 | 13.038, 9.807, 9.881, 9.999 | 12.214, 10.325, 11.361, 10.59 | 2.172, 2.57, 2.336, 2.506 | 2.421 | ok |
| hash | 3 | 4 | 9.703, 9.726, 9.8, 9.769 | 22.621, 22.796, 22.033, 22.767 | 1.173, 1.164, 1.204, 1.165 | 1.169 | ok |
| shm_hash | 3 | 4 | 9.709, 9.676, 9.672, 9.769 | 13.84, 14.599, 12.936, 13.824 | 1.917, 1.817, 2.051, 1.919 | 1.9180000000000001 | ok |

| nodes | backend | runs | makespan s (each) | median | min-max | median read s per node | identical |
|---|---|---|---|---|---|---|---|
| 3 | flare | 4 | 118.5, 82.4, 82.1, 82.8 | 82.6 | 82.1-118.5 | [3.4, 2.7, 4.7] | True |
| 3 | filesystem | 4 | 92.0, 93.5, 95.6, 94.6 | 94.0 | 92.0-95.6 | [5.3, 5.0, 16.2] | True |
| 3 | hash | 4 | 90.4, 93.0, 92.2, 94.3 | 92.6 | 90.4-94.3 | [9.8, 9.1, 13.9] | True |
| 3 | shm_hash | 4 | 87.9, 88.0, 88.1, 88.5 | 88.1 | 87.9-88.5 | [5.7, 4.9, 10.4] | True |

### Job 9253695: 1 node, 3 rounds, 64 GB RAM tier

Nodes: 1 (x4118c3s7b0n0); clio-fs RAM tier 64 GB/node, 16 runtime threads, shm cache 8 GB.

| backend | nodes | deployments | up s | stage s | stage GB/s (each) | median GB/s | namespace |
|---|---|---|---|---|---|---|---|
| single_fs | 1 | 3 | 9.957, 9.74, 9.737 | 27.462, 27.891, 27.984 | 0.966, 0.951, 0.948 | 0.951 | ok |
| shm_single | 1 | 3 | 9.648, 9.795, 9.661 | 23.352, 25.445, 25.648 | 1.136, 1.043, 1.035 | 1.043 | ok |

| nodes | backend | runs | makespan s (each) | median | min-max | median read s per node | identical |
|---|---|---|---|---|---|---|---|
| 1 | flare | 3 | 274.0, 229.0, 230.3 | 230.3 | 229.0-274.0 | [10.8] | True |
| 1 | single_fs | 3 | 229.4, 233.4, 233.8 | 233.4 | 229.4-233.8 | [10.9] | True |
| 1 | shm_single | 3 | 229.9, 228.9, 230.6 | 229.9 | 228.9-230.6 | [10.9] | True |

### Conclusions

- **/flare is cold only once.** The first /flare run of each job is slow:
  118.5 s on 3 nodes and 274 s on 1 node. Every later one is fast: 82.1–82.8
  s and 229–230 s. The 25 GB fits in each node's memory, so the
  Lustre client cache serves the later reads. The single-run jobs had one
  cold /flare run each, which is where the earlier "clio-fs is faster" came
  from.
- **Warm /flare is as fast as clio-fs or faster.**
  - 3 nodes: /flare takes 82.6 s (median). From clio-fs, `shm_hash` takes
    88.1 s, `hash` 92.6 s and `filesystem` 94.0 s.
  - 1 node: /flare takes 230.3 s, `shm_single` 229.9 s and `single_fs`
    233.4 s, all within 1–2%.
  - The analysis is compute-bound, and the slowest node still reads for
    10–16 s from clio-fs, against ~5 s from warm /flare.
- **What clio-fs saves is the cold read, and staging costs about as much.**
  - Cold /flare costs 36 s more than warm on 3 nodes and 44 s more on 1 node.
  - Staging into clio-fs costs 10–23 s on 3 nodes and 23–28 s on 1 node,
    with 10 s more to bring clio-fs up.
  - For a single analysis pass the two come out roughly even. clio-fs pays
    off only when the data is read again on nodes whose Lustre cache is cold.
  - Corrected by the uncached jobs below: most of the 36 s was starting
    Python on a fresh node, not reading data. Uncached /flare costs about
    8 s, and it beats clio-fs end to end.
- **Best backends:**
  - 3 nodes, analysis: `shm_hash` is the fastest clio-fs backend and the
    steadiest (87.9–88.5 s over 4 runs, against 90.4–94.3 for `hash` and
    92.0–95.6 for `filesystem`).
  - 3 nodes, staging: `filesystem` is fastest in this job (2.42 GB/s,
    against 1.92 for `shm_hash` and 1.17 for `hash`). It staged at only
    1.3–1.4 GB/s in the two earlier jobs, so its staging speed varies
    between allocations; `hash` and `shm_hash` were consistent across jobs.
  - 1 node: `shm_single` stages faster than `single_fs` (1.04 against 0.95
    GB/s) and analyses as fast as warm /flare.
- **Capacity:** `single_fs` and `shm_single` need more than 1.2× the data
  size in the RAM tier. 26.5 GB filled 32 GB, but fit in 64 GB.
- **Correctness:** all 25 timed runs of the repeats, like every earlier run,
  give output identical to the single-node reference.

## Uncached (2026-12-23)

Jobs 9254775, 9254798, 9254838 and 9254917 each ran on 3 fresh nodes
that no earlier job had used. Each job has three positions. Position 1
gives every node one of the three shares; positions 2 and 3 rotate them,
so each node reads each share once per job. Each read is therefore
uncached on that node, whether from /flare or (for clio-fs) when staging
from /flare. Jobs alternate the order: /flare, `shm_hash`, /flare, then
`shm_hash`, /flare, `shm_hash`. For clio-fs the total counts bringing it
up, staging and the analysis.

| job | pos | source | offset | up s | stage s | analysis s | total s | read s per node | identical | nodes seen before |
|---|---|---|---|---|---|---|---|---|---|---|
| 9254775 | 1 | flare | 0 | 0.0 | 0.0 | 137.8 | 137.8 | [6.38, 30.427, 12.101] | True | - |
| 9254775 | 2 | flare | 2 | 0.0 | 0.0 | 91.3 | 91.3 | [11.044, 6.651, 12.246] | True | - |
| 9254798 | 1 | shm_hash | 0 | 19.6 | 20.1 | 95.0 | 134.7 | [5.88, 4.779, 10.912] | True | - |
| 9254798 | 2 | flare | 1 | 0.0 | 0.0 | 91.3 | 91.3 | [14.19, 9.812, 6.549] | True | - |
| 9254798 | 3 | shm_hash | 2 | 9.8 | 42.7 | 90.1 | 142.6 | [11.071, 5.01, 5.438] | True | - |
| 9254838 | 1 | flare | 0 | 0.0 | 0.0 | 674.6 | 674.6 | [6.769, 9.727, 12.241] | True | - |
| 9254838 | 2 | flare | 2 | 0.0 | 0.0 | 120.8 | 120.8 | [24.937, 18.456, 31.044] | True | - |
| 9254917 | 1 | shm_hash | 0 | 12.0 | 32.3 | 111.3 | 155.7 | [5.512, 5.028, 11.516] | True | - |
| 9254917 | 2 | flare | 1 | 0.0 | 0.0 | 90.1 | 90.1 | [12.214, 9.734, 6.256] | True | - |
| 9254917 | 3 | shm_hash | 2 | 13.0 | 18.4 | 88.0 | 119.4 | [9.497, 5.086, 5.433] | True | - |

| source | runs | total s median | min-max | analysis s median | stage s median | total s at pos 1 | total s at pos 2-3 |
|---|---|---|---|---|---|---|---|
| flare | 6 | 106.0 | 90.1-674.6 | 106.1 | 0.0 | 406.2 (n=2) | 91.3 (n=4) |
| shm_hash | 4 | 138.6 | 119.4-155.7 | 92.5 | 26.2 | 145.2 (n=2) | 131.0 (n=2) |

Two deployments failed while staging; the driver bug is fixed. Every node
ran `mkdir -p` on the shared `well/` directory at the same moment, which
raced in the shared namespace (EEXIST). The node that lost then ran `cp`
from the wrong directory. One node now creates the directory, and every
node checks that it can see it before copying. In job 9254838 the
clio-core runtimes logged "a peer held this node dead", and the
`shm_hash` mount timed out on all three nodes. In the same window the
first /flare run lost 197–581 s per node outside the analysis itself (its
analysis took 80–93 s per node). Later deployments in that job ran
normally, so its positions 1 and 2 are a system disturbance, not results.

Where the first-run cost goes (time on each node outside `well_verify`
itself, mostly starting Python from the venv on /flare):

| run | position 1 | positions 2–3 |
|---|---|---|
| /flare, job 9254775 | 12.1 s | 0.3 s |
| `shm_hash`, job 9254798 | 5.0 s | 0.4 s |
| `shm_hash`, job 9254917 | 21.4 s | 0.6 s |
| /flare, job 9254838 (disturbed) | 197–581 s | 0.4 s |

### Conclusions

- **Most of the first-run cost is starting Python, not reading data.** On
  a node's first run in a job, start-up takes 5–21 s; later runs start in
  about 0.4 s. It hits whichever source runs first, clio-fs included. The
  "cold /flare" cost in the repeats (118.5 against 82.6 s) was mostly this
  start-up, plus one node reading slowly.
- **Uncached /flare costs about 8 s.** With Python warm, /flare reading
  shares a node has not read before takes 90.1–91.3 s (3 clean runs),
  against 82.6 s warm.
- **Uncached /flare beats clio-fs end to end.** At the same positions,
  `shm_hash` analyses in 88.0–90.1 s, only 1–3 s faster than uncached
  /flare. Bringing it up and staging cost 31–52 s more, so its totals are
  119–143 s against 90–91 s.
- **clio-fs pays off only for repeated reads.** It needs to save about
  30–50 s, which takes at least several analysis passes over the staged
  data, and warm /flare (82.6 s) is faster per pass anyway.

## shm cache size (2026-12-23)

The same three later jobs (9254798, 9254838, 9254917) end with
`shm_hash` and `filesystem` deployments using the default 8 GB shm cache
and a 32 GB one (`<backend>:3@<GB>`), in alternating order. Each node
stores about 9 GB of data, which does not fit in 8 GB but fits in 32 GB.
Every node has read all the data from /flare by then, so staging starts
equally warm for all of them.

| backend | cache | runs | analysis s (each) | median | slowest node read s | up s median | stage GB/s median |
|---|---|---|---|---|---|---|---|
| `shm_hash` | 8 GB | 2 | 88.1, 88.3 | 88.2 | 9.8–9.9 | 9.8 | 1.75 |
| `shm_hash` | 32 GB | 3 | 84.8, 85.4, 84.2 | 84.8 | 6.1–6.8 | 17.9 | 1.76 |
| `filesystem` | 8 GB | 3 | 94.5, 97.2, 93.6 | 94.5 | 14.8–16.6 | 9.8 | 2.32 |
| `filesystem` | 32 GB | 3 | 87.2, 84.3, 86.0 | 86.0 | 6.6–8.2 | 17.3 | 2.23 |

The third `shm_hash` 8 GB deployment failed in the staging race described
above.

- **A cache that holds the node's share speeds up the analysis.** 32 GB
  cuts the analysis by 3.4 s (4%) for `shm_hash` and 8.5 s (9%) for
  `filesystem`, because the slowest node's reads drop from 10–17 s to
  6–8 s. With it, the two backends come out alike (84.8 and 86.0 s), within
  2–4 s of warm /flare (82.6 s, measured on other nodes).
- **A bigger cache takes longer to bring up.** Up takes about 17.5 s
  instead of 9.8 s, which uses up the `shm_hash` gain in a single pass.
  Staging speed does not change.

## Next

- Start Python from node-local storage, so the first-run start-up stops
  hiding in the first measurement.
- Several analysis passes over one staged clio-fs, to find where it starts
  to beat /flare.
- Why `single_fs` needs more than 32 GB of RAM tier for 26.5 GB.
