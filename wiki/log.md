# Wiki Log

## [2026-12-10] perf | ALCF model sweep with clio-agent: clio-core vs files
- Ran 15 endpoints × {cte, posix} (30 runs) with clio-agent `develop`
  caff72b08: 11 on Tara, mistral-large-4-nvfp4 on Minerva, and 3 Metis
  models new to the benchmark.
- 3 runs failed for infrastructure reasons (an expired token, two dropped
  streams) and were repeated.
- Mistral-Large-3 (32k context) cannot hold clio-agent's prompt.
- Scorer: 16 checks, 8 of them discovery checks that paper.txt cannot pass
  (paper 6/16, 0/8). Regex false negatives were fixed after reading every
  failed check: TiB mislabelled as TB, "dt=0", and persistence averaging
  (±10%, never a number printed in the paper).
- Best: muse-spark-bf16 15/16 (posix); inkling-2-small 14/16 (cte);
  mistral-large-4 and -nvfp4 14/16 (posix).
- Agents found I-7 (helmholtz Δt ×40 across files); it was checked and
  added to the findings.
- No contamination.

## [2026-12-10] fix | clio-core: HTTP 429 from Hugging Face during ingest
- The ingest comparison lost files to 429s. CAE followed `resolve/ → CDN`
  on every 16 MB part, about 1,700 rate-limited requests.
- Fixed in hyoklee/core `fix/cae-web-resolve-once` (f5a4a90d6): resolve once
  per file and cache the link. Its test fails without the fix.
- Re-measured: 0 errors; prefetch ingest 43.4 s.

## [2026-12-10] perf | data access with and without clio-core
- `bench/well/perf_access.sh`: 3 cold reps plus 5 warm reps. Warm analysis
  219.6 s (h5py) against 222.6 s (CTE); compute-bound. Identical JSON.
- `bench/well/perf_ingest.sh`: curl 17.2 s; CAE 80.4 s; with
  `feat/cae-omni-prefetch` (dc57fe1cb), 43.4 s.

## [2026-12-10] ingest | the Well test splits into clio-core
- Updated clio-core to `dev` (worktree `~/clio-core.dev.wrk`) and
  clio-agent to `develop` caff72b08.
- Wrote `omni/make_omni.py` → `omni/the_well.omni.yaml` (68 transfers).
- Fixed the shared-prefix manifest in hyoklee/core `fix/cae-manifest-merge`
  (aeb4ec822).
- Moved all bulk data, builds and caches to `/lus/flare`, and cleaned
  `/home` (core dumps, stale builds, caches: 123 → 96 GB).

## [2026-12-10] analysis | paper vs data
- Read every HDF5 header on Hugging Face remotely (1,064 files) and every
  value of five test splits.
- Wrote `doc/well_key_findings.md` and created this wiki.
