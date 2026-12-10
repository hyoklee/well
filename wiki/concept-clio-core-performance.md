# Concept: analysing the Well with and without clio-core

Measured 2026-12-10 on aurora-uan-0010. The data is the five test splits:
68 HDF5 files plus 5 stats.yaml, 26.5 GB. The full report is
[../doc/20261210_well_clio_cae_alcf_models.md](../doc/20261210_well_clio_cae_alcf_models.md).

## Getting the data (cold): [perf_ingest.sh](../bench/well/perf_ingest.sh)

| Mode | Mean of 3 |
|---|---|
| curl, 8 files at a time | 17.2 s |
| CAE, one file at a time | 80.4 s |
| CAE with `feat/cae-omni-prefetch` (8 jobs) | 43.4 s (download 9 s, assimilation 34 s) |

- Before `fix/cae-web-resolve-once`, Hugging Face answered HTTP 429 to
  CAE's per-part redirects. Prefetch then lost 11 of 68 files and took
  over 200 s.
- Details: [concept-cae-web-hdf5-ingest.md](concept-cae-web-hdf5-ingest.md).

## Analysis: [perf_access.sh](../bench/well/perf_access.sh), the same `well_verify.py` on two backends

| | Without (curl + h5py) | With clio-core |
|---|---|---|
| Get + analyse, 3 cold reps | 241.9 s | 337.3 s (ingest before prefetch, 84.0 s) |
| Warm analysis, 5 reps | 219.6 s (reads 8.4 s) | 222.6 s (reads 11.5 s) |

Identical JSON output in every rep.

**Why no speed-up here** (unlike jerk's 2.7×):
- The analysis is about 96% NumPy compute: VRMSE over sliding windows of
  26.5 GB.
- The files are large, contiguous and unchunked fp32. h5py reads them from
  the Lustre page cache at near memory speed.
- CTE reads assemble 1.5 MB blobs into a buffer instead, which costs about
  3 s more.

clio-core pays off where the files are many and small (jerk), or where the
point is to query tensors by tag across files without keeping a copy.

**Inside agents:** see [concept-alcf-models.md](concept-alcf-models.md) for
how long the agents' own `verify.py` scripts take to re-run on each backend.
