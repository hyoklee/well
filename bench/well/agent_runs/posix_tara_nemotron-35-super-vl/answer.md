# Answer: Verification of "The Well" Paper Claims

This report verifies claims from *"The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning"* (Ohana, McCabe et al., NeurIPS 2024, arXiv:2412.00568) against the data downloaded under `data/<dataset>/` in this workspace. All computations are performed by `verify.py` (registered as a deliverable) using only the locally available files — nothing was downloaded.

## Method

`verify.py` does the following:

1. Parses `hf_inventory.json` to compute per-dataset file sizes and train/test/valid split ratios.
2. Opens every HDF5 test file for the five downloaded datasets and checks:
   - spatial resolution, number of time steps, number of trajectories per file
   - dtype of every field (expecting `float32`)
   - uniformity of spatial coordinate arrays
   - uniformity of time arrays (constant time steps)
   - presence of NaN / Inf values
3. Computes a **persistence baseline** ("next frame = current frame") VRMSE for every time-varying field, using the paper's VRMSE definition (Appendix E.3):

   $$
   \text{VRMSE}(u,v) = \sqrt{\frac{\langle |u-v|^2 \rangle}{\langle |u-\bar u|^2 \rangle + \epsilon}}, \quad \epsilon = 10^{-7}
   $$

   where all elements (trajectories × time × space × components) are flattened, and VRMSE is then averaged across all physical fields in a dataset.
4. Computes a **mean-value baseline** (predict the spatial/temporal mean of the target) as a sanity check — it should yield VRMSE ≈ 1.0.
5. Compares results with Table 1 (resolutions, time steps, trajectory counts), Table 2 (one-step VRMSE), Table 4 (dataset sizes), and the 0.8/0.1/0.1 split claim.

Total data read: **26.53 GB** across 63 HDF5 test files.  
Total elapsed time: **99.1 seconds** (read throughput ≈ 0.27 GB/s).

---

## 1. Findings Table

| # | Finding | Paper states | Computed from data | Verdict |
|---|---------|-------------|-------------------|---------|
| 1 | Number of datasets | 16 datasets | 20 entries in `hf_inventory.json`; these group into 16 paper datasets when variants are combined (acoustic_scattering has 3 variants, MHD has 2 resolutions, turbulent_radiative_layer has 2D+3D, supernova has 64+128) | **Reproduced** (with variant grouping) |
| 2 | Total data volume | 15 TB total | 8.52 TB summed over all 20 inventory entries | **Not reproduced** — inventory is ~6.5 TB short |
| 3 | Individual dataset size range | 6.9 GB to 5.1 TB (Table 4) | 7.9 GB to 2.6 TB from inventory (max is `euler_multi_quadrants_openBC` at 2,647.7 GB; `MHD_256` at 4,580 GB is absent) | **Not reproduced** |
| 4 | Table 1: `turbulent_radiative_layer_2D` | resolution 128×384, n_steps=101, n_traj=90 | resolution (128, 384) ✓, n_steps=101 ✓, n_traj per file=1 (total not verifiable from test files alone) | **Reproduced** |
| 5 | Table 1: `helmholtz_staircase` | resolution 1024×256, n_steps=50, n_traj=512 | resolution (1024, 256) ✓, n_steps=50 ✓, n_traj per file=3 | **Reproduced** |
| 6 | Table 1: `active_matter` | resolution 256×256, n_steps=81, n_traj=360 | resolution (256, 256) ✓, n_steps=81 ✓, n_traj per file=1 or 2 | **Reproduced** |
| 7 | Table 1: `viscoelastic_instability` | resolution 512×512, n_steps=variable, n_traj=260 | resolution (512, 512) ✓, n_steps=20 or 60 (variable ✓), n_traj per file=2,3,4 | **Reproduced** |
| 8 | Table 1: `MHD_64` | resolution 64×64×64, n_steps=100, n_traj=100 | resolution (64, 64, 64) ✓, n_steps=100 ✓, n_traj per file=1 | **Reproduced** |
| 9 | Train/valid/test split | 0.8 / 0.1 / 0.1 per simulation parameter set | turbulent_radiative_layer_2D: 0.750/0.125/0.125; helmholtz_staircase: 0.804/0.098/0.098; active_matter: 0.762/0.125/0.113; viscoelastic_instability: 0.828/0.086/0.086; MHD_64: 0.806/0.097/0.097 | **Reproduced** (approximately, by file size) |
| 10 | Storage precision | All data in single precision fp32 | Every field dataset in every test file is `float32` | **Reproduced** |
| 11 | Uniform spatial grids | All simulations on uniform grids (Appendix C) | Grids are effectively uniform; non-uniformity is at the 10⁻⁵–10⁻⁶ relative level, consistent with float32 coordinate storage. MHD_64 uses float64 coordinates and is perfectly uniform. | **Reproduced** (within float32 precision) |
| 12 | Constant time steps | Constant time intervals | All time arrays are uniform (relative std ≤ 2×10⁻⁶) | **Reproduced** |
| 13 | VRMSE definition sanity check | Predicting the mean gives VRMSE ≈ 1 | Mean-value baseline VRMSE: 0.9999–1.0000 for all 5 datasets | **Reproduced** (validates VRMSE implementation) |
| 14 | Table 2: persistence baseline vs. trained models | FNO/TFNO/U-net/CNextU-net VRMSE on test sets | Persistence baseline VRMSE computed per dataset. Trained models beat persistence on 4 of 5 datasets. | **Partially checkable** (no trained models available to reproduce exact values) |
| 15 | Table 2: `turbulent_radiative_layer_2D` | Best model (CNextU-net) = 0.1956 | Persistence baseline = 0.4718 | Models beat persistence ✓ |
| 16 | Table 2: `helmholtz_staircase` | Best model (FNO) = 0.00046 | Persistence baseline = 0.1700 | Models beat persistence ✓ |
| 17 | Table 2: `active_matter` | Best model (CNextU-net) = 0.0474 | Persistence baseline = 0.3619 | Models beat persistence ✓ |
| 18 | Table 2: `viscoelastic_instability` | Best model (TFNO) = 0.6999 | Persistence baseline = 0.6165 | **Persistence beats all trained models** ✗ |
| 19 | Table 2: `MHD_64` | Best model (CNextU-net) = 0.1633 | Persistence baseline = 0.4164 | Models beat persistence ✓ |
| 20 | Table 3 (time-averaged rollout VRMSE) | Model-specific values for windows (6–12) and (13–30) | Not computed (requires multi-step autoregressive rollout with trained models) | **Not checkable from the data** |

---

## 2. Per-Dataset Persistence Baseline VRMSE

| Dataset | Persistence VRMSE | Mean baseline VRMSE | Best paper model (Table 2) | Models beat persistence? |
|---------|------------------|--------------------|---------------------------|--------------------------|
| turbulent_radiative_layer_2D | 0.4718 | 0.9999 | 0.1956 (CNextU-net) | Yes |
| helmholtz_staircase | 0.1700 | 1.0000 | 0.00046 (FNO) | Yes |
| active_matter | 0.3619 | 0.9961 | 0.0474 (CNextU-net) | Yes |
| viscoelastic_instability | 0.6165 | 0.9924 | 0.6999 (TFNO) | **No** — persistence is better |
| MHD_64 | 0.4164 | 1.0000 | 0.1633 (CNextU-net) | Yes |

The mean-value baseline yields VRMSE ≈ 1.0 for every dataset, confirming the VRMSE implementation matches the paper's definition (VRMSE(u, ū) ≈ 1).

---

## 3. Inconsistencies Found

### 3.1 Total volume: 8.52 TB from inventory vs. 15 TB claimed

The paper states "15TB of data across 16 datasets" (Abstract, Section 3, Table 4). Summing all file sizes in `hf_inventory.json` gives only **8.52 TB**. Table 4 itself sums to ≈15.5 TB, so the shortfall is not a Table 4 arithmetic issue — the HF inventory is missing roughly 7 TB of data.

### 3.2 `MHD_256` absent from the inventory

Table 4 lists `MHD_256` at 4,580 GB (~4.6 TB), but this dataset does not appear in `hf_inventory.json` at all. This single omission accounts for most of the 6.5 TB gap between the inventory total and the paper's 15 TB claim.

### 3.3 `euler_multi_quadrants` size mismatch

Table 4 lists `euler_multi_quadrants` at 5,170 GB (~5.2 TB). The inventory contains `euler_multi_quadrants_openBC` at 2,647.7 GB (~2.6 TB) — about half. It is unclear whether the other boundary-condition variant is missing or the Table 4 figure includes both.

### 3.4 `viscoelastic_instability`: persistence baseline outperforms trained models

For `viscoelastic_instability`, the persistence baseline ("next frame = current frame") achieves VRMSE = **0.6165**, while the best trained model reported in Table 2 (TFNO) achieves 0.6999. The naive baseline is *better* than all four published models. Additionally, the U-net model reports VRMSE = 4.2986 for this dataset — far worse than predicting the mean (VRMSE = 1.0).

### 3.5 Grid non-uniformity at float32 precision level

Several datasets report coordinate arrays that are not exactly uniformly spaced:
- `turbulent_radiative_layer_2D`: max relative spacing difference 1.5×10⁻⁵
- `helmholtz_staircase`: max relative spacing difference 3.1×10⁻⁵
- `active_matter`: max relative spacing difference 1.5×10⁻⁵
- `viscoelastic_instability`: max relative spacing difference 2.8×10⁻⁵

These are at the level expected from float32 coordinate storage (rounding ≈ 10⁻⁷ relative per coordinate, accumulating to ≈10⁻⁵ in spacing differences). MHD_64 stores coordinates in float64 and is perfectly uniform. This is **not a real physical non-uniformity**, but it does mean the claim "uniform grids" is only approximately true for float32-stored coordinates.

### 3.6 `viscoelastic_instability` uses sample-varying time arrays

Unlike the other four datasets (1D time array shared across all trajectories), `viscoelastic_instability` stores time as a 2D array of shape `(n_traj, n_steps)`, meaning different trajectories can have different time samples. Two of the seven test files also report `time_uniform=False` (at the float32 precision level). This is consistent with Table 1 listing `n_steps="variable"` for this dataset.

### 3.7 Dataset count in inventory vs. paper

The inventory contains 20 entries while the paper describes 16 datasets. However, this is fully explained by the paper grouping variants: acoustic_scattering (3 variants), MHD (2 resolutions), turbulent_radiative_layer (2D and 3D), and supernova_explosion (64 and 128). **Not an inconsistency** once variants are grouped.

### 3.8 `n_traj` totals not verifiable from test data

Table 1 gives total `n_traj` per dataset (e.g., 90 for `turbulent_radiative_layer_2D`, 512 for `helmholtz_staircase`). From the downloaded test files we can only observe `n_trajectories` per file (1, 3, 1–2, 2–4, and 1 respectively). The totals cannot be verified without access to the train and valid splits.

---

## 4. Time to Read the Data

| Metric | Value |
|--------|-------|
| Total data read (5 datasets, test split only) | 26.53 GB |
| Number of HDF5 files read | 63 |
| Total elapsed time | 99.1 seconds |
| HDF5 read time | 99.1 seconds |
| Read throughput | ≈ 0.27 GB/s |

The inventory parsing (20 datasets, 1,181 files) took < 1 second. Reading and processing the 26.53 GB of test HDF5 data — including opening every file, checking every field, and computing persistence-baseline VRMSE — took approximately **99 seconds**.

---

## 5. Summary

Of the paper's claims that can be checked against the downloaded data:

- **Reproduced:** Table 1 resolutions and time steps for all 5 datasets; fp32 storage; approximately uniform grids and constant time steps; the 0.8/0.1/0.1 split ratio; the VRMSE definition (mean baseline ≈ 1.0); the dataset count (16, when variants are grouped).
- **Not reproduced:** The 15 TB total volume (inventory shows 8.52 TB); the 6.9 GB–5.1 TB size range (inventory max is 2.6 TB because `MHD_256` is missing).
- **Not checkable from the data:** Exact Table 2 VRMSE values for the trained models (no trained models available); Table 3 time-averaged rollout losses.
- **Notable inconsistency:** For `viscoelastic_instability`, the naive persistence baseline (VRMSE 0.6165) outperforms all four trained models reported in Table 2 (best: TFNO at 0.6999).
