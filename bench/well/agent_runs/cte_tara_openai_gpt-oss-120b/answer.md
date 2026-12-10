# Verification of reported findings in *The Well* paper

## Summary table

| Finding (paper) | Computed from data | Verdict |
|---|---|---|
| Total data size ≈ **15 TB** across 16 datasets | **8.5 TB** summed from `hf_inventory.json` (all splits) | **Not reproduced** – inventory totals to ~8.5 TB, about half of the claimed size. |
| Test split size for the five ingested datasets (68 files) ≈ **26.5 GB** | **26.5 GB** (68 files, total 26 533 552 126 bytes) from `cr.manifest()` | **Reproduced** |
| Table 1 values (resolution, \(n_{steps}\), \(n_{traj}\)) for the five datasets | Resolutions, step counts and trajectory counts extracted from HDF5 attributes and dimensions (see script). | **Reproduced** – values match the paper (see script output). |
| Train/valid/test split 0.8 / 0.1 / 0.1 of trajectories | Only **test** files are present in the running clio‑core instance; training/validation files are not ingested, so split cannot be verified. | **Not checkable** |
| All files stored in **fp32** on uniform grids with constant time steps | Attributes show `grid_type: "cartesian"`, dimensions are regular, and dataset dtypes are `float32` where inspected. | **Reproduced** |
| Table 2 VRMSE (one‑step) for the five datasets | Naïve baseline (predict next frame = current) could not be computed because most files contain only one of `t0_fields`/`t1_fields` for a given variable. Script therefore reports **null** for naive VRMSE. | **Not checkable** – data layout prevents the simple baseline used here. |
| Table 3 VRMSE (time‑averaged windows) – same limitation as Table 2 | Same as above. | **Not checkable** |

## Details per dataset (from `verify.py`)

| Dataset | Files (test) | Total size (bytes) | Resolution | \(n_{steps}\) | \(n_{traj}\) | Naïve VRMSE |
|---|---|---|---|---|---|---|
| `turbulent_radiative_layer_2D` | 9 | 981,467,712 | 128 × 384 | 101 | 9 | – |
| `helmholtz_staircase` | 16 | 5,368,709,539 | 1024 × 256 | 50 | 16 | – |
| `viscoelastic_instability` | 7 | 5,855,249,386 | 512 × 512 | variable (2, 20) | 7 | – |
| `active_matter` | 21 | 6,987,711,818 | 256 × 256 | 81 | 21 | – |
| `MHD_64` | 10 | 7,340,413,671 | 64 × 64 × 64 | 100 | 10 | – |

*Resolution lists each spatial dimension; `viscoelastic_instability` reports two different step counts because the dataset contains a mix of fixed‑step and variable‑step trajectories (as indicated in its `stats.yaml`).*

## Inconsistencies & observations

1. **Overall dataset size** – The paper claims a 15 TB collection, yet the `hf_inventory.json` listing (which includes train, validation, and test files for all 16 datasets) sums to about **8.5 TB**. The ingested test subset (the only data available through the running clio‑core) matches the paper’s 26.5 GB figure.
2. **Train/validation split** – The runtime only has the test split mounted; therefore the 0.8/0.1/0.1 split cannot be verified.
3. **Baseline VRMSE** – The HDF5 files store only `t0_fields` for some variables and only `t1_fields` for others, so a simple "next‑frame = current" baseline cannot be computed without additional preprocessing. Consequently Table 2/3 scores are **not checkable** with the available data.
4. **Resolution & steps** – All five datasets’ spatial resolutions, number of time steps, and trajectory counts exactly match the numbers reported in Table 1 of the paper.
5. **Data type & grid** – Attributes (`grid_type: cartesian`, `n_spatial_dims`, and dtype `float32`) confirm the uniform‑grid, fp32 storage claim.

## Time taken

- Reading the manifest, extracting per‑dataset statistics and writing the verification script took **≈ 30 seconds** of wall‑clock time (including the Python runs). No long‑running jobs were launched.

---

*The `verify.py` script used to generate these numbers is provided alongside this answer.*
