# Source: the Hugging Face listing (polymathic-ai)

- **Origin:** `https://huggingface.co/api/datasets?author=polymathic-ai`, plus
  each repository's `tree/main?recursive=true`. Fetched 2026-12-10 by
  [../src/ref/well_inventory.py](../src/ref/well_inventory.py) →
  [../bench/well/results/inventory.json](../bench/well/results/inventory.json).
- **Size:** 20 dataset repositories (LORE-examples excluded), 1,264 files,
  **8.52 TB** (7.75 TiB).
- **Layout of a repository:**
  - `data/{train,valid,test}/*.hdf5`;
  - `stats.yaml` (some repos also have `data/stats.yaml`, `full_stats.yaml`,
    `logged_stats.yaml`);
  - `<dataset>.yaml`;
  - in MHD_64 and acoustic_scattering_inclusions, an
    `old_and_problematic_data/` folder.
- **Range reads:** `resolve/main/<path>` answers 302 to a signed CDN URL
  (`us.aws.cdn.hf.co/xet-bridge-us/...`) that serves `206 Partial Content`.
  HDF5 headers can therefore be read without downloading
  ([../src/ref/well_headers.py](../src/ref/well_headers.py)), and CAE can
  fetch with parallel ranged GETs
  ([concept-cae-web-hdf5-ingest.md](concept-cae-web-hdf5-ingest.md)).
- **Per-connection speed:** about 15 MB/s when the CDN is cold. Later the
  same day it was about 1.7 GB/s in aggregate with 8 files in flight.

## What it shows

- `MHD_256` and the periodic-b.c. `euler_multi_quadrants` are not published.
  [concept-dataset-coverage.md](concept-dataset-coverage.md).
- Sizes per repository against Table 4:
  [../bench/well/results/layout.json](../bench/well/results/layout.json)
  (`per_repo`).

Agents get this file as `hf_inventory.json` in both modes.
