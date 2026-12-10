# Wiki Index

## Overview

- [Overview](overview.md) — the Well, what the data shows, clio-core and ALCF models in one page
- [Schema](CLAUDE.md) — how this wiki is kept
- [Log](log.md) — what was done, newest first

## Reports (../doc)

- [Key findings](../doc/well_key_findings.md) — paper vs Hugging Face data; 7 inconsistencies, persistence baselines
- [2026-12-10 performance](../doc/20261210_well_clio_cae_alcf_models.md) — ingest and analysis with/without clio-core; 15 ALCF models × {clio-core, files}

## Sources

- [Paper](source-paper.md) — arXiv:2412.00568v3, the claims used as checks
- [Hugging Face listing](source-hf-inventory.md) — 20 repos, 1,264 files, 8.52 TB
- [Well HDF5 files](source-well-hdf5.md) — layout; the five datasets read in full
- [OMNI](source-omni.md) — `omni/the_well.omni.yaml`: 68 https transfers → `iowarp::well/<dataset>`

## Concepts — data

- [Paper vs data](concept-paper-vs-data.md) — running list of inconsistencies
- [Dataset coverage](concept-dataset-coverage.md) — 8.52 of 15.5 TB; MHD_256 and periodic euler missing
- [Table 1 layout and split](concept-table1-layout.md) — trajectory counts, split fractions, n_trajectories = −1550
- [Time steps and grids](concept-time-and-grids.md) — repeated visco stamps, RT Δt, helmholtz Δt ×40, RSG log-r
- [Persistence baseline](concept-persistence-baseline.md) — copy-last-frame beats Table 3 on active_matter and MHD_64
- [VRMSE](concept-vrmse.md) — definition; Table 2 vs its own text (10 of 17, not 8)

## Concepts — clio-core and agents

- [CAE web HDF5 ingest](concept-cae-web-hdf5-ingest.md) — Hugging Face → CTE; manifest merge, prefetch, resolve-once fixes
- [clio-core performance](concept-clio-core-performance.md) — 43 s ingest vs 17 s curl; analysis 222.6 s vs 219.6 s warm
- [ALCF models](concept-alcf-models.md) — Tara, Minerva, Metis endpoints; sweep scores
- [clio-agent harness](concept-clio-agent-harness.md) — unattended runs, locks, contamination grep
- [Keep bulk data off /home](concept-home-quota.md) — EDQUOT from core dumps; what lives on /lus/flare

## Related wikis

- [jerk](https://github.com/hyoklee/jerk) — MM-CleanJerk; the pattern and harness this repo follows
