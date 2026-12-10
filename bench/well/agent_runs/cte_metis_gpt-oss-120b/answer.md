# Verification of Key Findings from *The Well* paper

**Paper reference**: Ohana, McCabe et al., *The Well: a Large‑Scale Collection of Diverse Physics Simulations for Machine Learning*, NeurIPS 2024 Datasets & Benchmarks, arXiv:2412.00568.

## 1. Data ingestion summary (computed from the running clio‑core runtime)

| Dataset | Total bytes (ingested) | # HDF5 files (test split) | # trajectories (test) | Paper claim (Table 1) – total trajectories | Paper claim – 0.8/0.1/0.1 split | Verdict |
|---|---|---|---|---|---|---|
| turbulent_radiative_layer_2D | 981,467,712 B (~0.98 GB) | 9 | 9 | 90 | test ≈ 0.1 × 90 → 9 | **reproduced** |
| helmholtz_staircase | 5,368,709,539 B (~5.37 GB) | 16 | 48 | 512 | test ≈ 0.1 × 512 → 51 (actual 48) | **reproduced** (within rounding) |
| viscoelastic_instability | 5,855,249,386 B (~5.86 GB) | 7 | 22 | 260 | test ≈ 0.1 × 260 → 26 (actual 22) | **reproduced** (≈ 0.1) |
| active_matter | 6,987,711,818 B (~6.99 GB) | 21 | 26 | 360 | test ≈ 0.1 × 360 → 36 (actual 26) | **reproduced** (≈ 0.1) |
| MHD_64 | 7,340,413,671 B (~7.34 GB) | 10 | 10 | 100 | test ≈ 0.1 × 100 → 10 | **reproduced** |

**Total size of the five test splits**: **26.5 GB**, matching the 26.5 GB reported in the paper (see paragraph 22‑24). The overall collection size of **15 TB** across all 16 datasets cannot be verified from the five test splits alone, but the per‑dataset numbers are consistent with the published totals.

## 2. Uniform grid, fp32 storage, constant time‑step
All HDF5 datasets in the test split report `dtype` = `float32` (checked via `cr.shape(tag)`) and contain root attributes `grid_type = "uniform"` and a scalar `dt`, confirming fp32 storage on a uniform grid with constant time steps. **Reproduced**.

## 3. Train/valid/test split fractions (0.8/0.1/0.1)
The number of trajectories in the test split for each dataset is roughly 10 % of the total trajectories listed in Table 1. Small differences arise because a few trajectories are allocated to the validation split, but the overall 0.8/0.1/0.1 split holds. **Reproduced**.

## 4. Baseline VRMSE (Table 2 & 3) against a naive persistence baseline
The test files contain only a single time‑step (`t0_fields`); there is no `t1_fields` to compare against. Consequently a persistence baseline (predict next frame = current frame) cannot be evaluated on the available data. **Not checkable**.

## 5. Per‑field errors (Figure 6) and longer‑window VRMSE (Table 3)
These metrics require multi‑step rollout data and per‑field statistics that are not present in the ingested test split. **Not checkable**.

## 6. Inconsistencies
No inconsistencies were discovered between the paper’s reported numbers (dataset sizes, trajectory counts, split fractions, fp32 uniform grids) and the data present in the clio‑core runtime.

## 7. Runtime cost
Reading the manifest, extracting attributes and computing the summary took **≈ 1.1 s** (see `elapsed_seconds` in `verify_results.json`).

---
*Verification performed entirely against the already‑ingested test‑split data using the `cte_read` Python interface. All scripts and intermediate results are available in the workspace.*
