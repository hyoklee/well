# well

An LLM wiki for **The Well**: a large-scale collection of diverse physics
simulations for machine learning (Ohana, McCabe et al., NeurIPS 2024 Datasets
and Benchmarks, arXiv:2412.00568; [doc/well.pdf](doc/well.pdf); data at
https://huggingface.co/polymathic-ai).

It follows the [LLM wiki pattern](llm-wiki.md) used by
[jerk](https://github.com/hyoklee/jerk). Start at
[wiki/index.md](wiki/index.md).

## Results

- **Paper vs data** ([doc/well_key_findings.md](doc/well_key_findings.md)).
  Every HDF5 header on Hugging Face (1,064 files) and every value of five
  test splits (26.5 GB) were checked.
  - **Reproduces:** fp32 everywhere, all resolutions, 11 Table 1 rows, Table
    4 sizes per repository, and no NaN or Inf.
  - **Seven inconsistencies:**
    - Hugging Face holds 8.52 TB, not 15 TB: MHD_256 and periodic euler are
      not published;
    - Table 1 counts are off for 6 datasets (active_matter 225, not 360);
    - the split is not 0.8/0.1/0.1 in 8 repositories;
    - `n_trajectories` = −1550 in euler_openBC files;
    - repeated time stamps in 8 of 22 viscoelastic test trajectories;
    - `old_and_problematic_data/` folders ship in the repositories;
    - helmholtz Δt changes 40× across files (found by the agents).
  - **Not in the paper:** copying the last frame beats every trained
    model's Table 3 rollout on active_matter and MHD_64. Also, the text's
    "CNextU-net best on 8 of 17" is 10 of 17 in its own Table 2.
- **clio-core**
  ([doc/20261210_well_clio_cae_alcf_models.md](doc/20261210_well_clio_cae_alcf_models.md)):
  - CAE ingests the 68 files from Hugging Face in 43.4 s with parallel
    prefetch, against 80.4 s without and 17.2 s for curl.
  - The analysis takes 222.6 s from clio-core and 219.6 s from the files
    (warm), with identical output. It is compute-bound on large contiguous
    arrays.
- **clio-fs on 3 Aurora nodes**
  ([doc/20261221_well_clio_fs_3node.md](doc/20261221_well_clio_fs_3node.md)):
  - Staging 26.5 GB /flare → clio-fs takes 10–23 s on 3 nodes (1.2–2.4
    GB/s, depending on the backend).
  - On 3 nodes (median of 4 interleaved runs), the analysis takes 82.6 s
    from warm /flare, against 88.1 s from `shm_hash` (the best clio-fs
    backend), 92.6 s from `hash` and 94.0 s from `filesystem`. A cold
    /flare read takes 118.5 s. On 1 node, `shm_single`, `single_fs` and
    warm /flare all take 230–233 s. Every run's output is identical.
  - Single runs had suggested that clio-fs beats /flare. That came from
    the first run on each fresh node, which mostly pays for starting
    Python (5–21 s).
  - Uncached /flare reads cost only about 8 s (90–91 s against 82.6 s
    warm). `shm_hash` analyses in 88–90 s, but bringing it up and staging
    add 31–52 s, so uncached /flare wins a single pass.
  - A 32 GB shm cache, which holds each node's share, cuts the clio-fs
    analysis to 84.8 s (`shm_hash`) and 86.0 s (`filesystem`), against
    88.2 and 94.5 s with the default 8 GB. Up takes about 8 s longer.
- **ALCF models through clio-agent** (same document): 15 endpoints on Tara,
  Minerva and Metis, each run with clio-core and with the files.
  - Best: muse-spark-bf16 15/16 on files, and inkling-2-small 14/16 on
    clio-core.
  - The two modes score the same on average.

## Layout

| Path | What |
|---|---|
| `wiki/` | the LLM-maintained wiki ([schema](wiki/CLAUDE.md)) |
| `doc/` | paper and reports |
| `omni/make_omni.py`, `omni/the_well.omni.yaml` | clio-core CAE OMNI: 68 Hugging Face test files → `iowarp::well/<dataset>` |
| `src/ref/` | reference analysis: `well_inventory.py`, `well_headers.py`, `well_layout.py`, `well_verify.py` (`<dir>` or `--cte`) |
| `bench/well/clio_fs/` | PBS job + driver: clio-fs on N nodes vs /flare |
| `bench/well/` | runtime config, `cte_read.py`, timing scripts, agent harness, scorer, results, each agent run's deliverables |

## Reproduce

```bash
source bench/well/clio_env.sh                 # clio-core build (see below)
bench/well/clio_run.sh                        # private runtime, port 9814
clio-cae omni/the_well.omni.yaml              # ingest from Hugging Face
PYTHONPATH=bench/well:$PYTHONPATH python src/ref/well_verify.py --cte
bench/well/perf_ingest.sh && bench/well/perf_access.sh
bench/well/sweep.sh && bench/well/score_agents.py <runs> --rerun > bench/well/results/agents.json
```

Until these are merged upstream, clio-core must be built from hyoklee/core
`well/dev-hdf5`, which merges four branches into `dev`:

| Branch | What it does |
|---|---|
| `fix/cae-hdf5-strings` | HDF5 string attributes |
| `fix/cae-manifest-merge` | the manifest of a prefix shared by several transfers |
| `feat/cae-omni-prefetch` | parallel download of an OMNI file's web sources |
| `fix/cae-web-resolve-once` | no HTTP 429 from Hugging Face |

clio-agent `develop` needed no change.
