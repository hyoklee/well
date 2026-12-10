# Verifying "The Well" paper findings

**Paper:** Ohana, McCabe et al., "The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning", NeurIPS 2024 Datasets & Benchmarks, arXiv:2412.00568.
**Data source:** clio-core runtime (test split of 5 datasets, ingested via the OMNI file `omni.yaml`). Nothing was downloaded; everything was read from the running clio-core runtime through `cte_read`.
**Script:** `verify.py` (this directory) computes every number below from the data.

## 1. Findings verification table

Verdicts: **reproduced** = confirmed by the data / **not reproduced** = contradicted by the data / **not checkable** = cannot be determined from the ingested data (only the test split is available) / **computed** = baseline computed from the data and compared.

| # | Finding the paper states | What I computed from the data | Verdict |
|---|--------------------------|-------------------------------|---------|
| 1 | 16 datasets, 15 TB total, individual datasets 6.9 GB – 5.1 TB (Abstract, §3, Table 1 region) | HF inventory (`hf_inventory.json`) lists **20 repositories** summing to **8.52 TB** (8517.9 GB). Notably `MHD_256` (in the paper) is absent from the inventory, so the inventory may be incomplete or the 15 TB figure reflects a different snapshot. | **Not reproduced** (20 repos ≠ 16; 8.52 TB ≠ 15 TB) |
| 2 | Format: uniform grids, constant time intervals, HDF5, fp32, shape `(n_traj, n_steps, coords)` (§3) | All **field arrays are float32**; grid type is `cartesian` (uniform); spatial axes are regular. Coordinate arrays may be float32/float64 and boundary masks are binary ("unknown") — those are not the state fields. | **Reproduced** (for the state fields) |
| 3 | Train/valid/test split 0.8/0.1/0.1 × n_traj, per dataset (§3) | Only the **test split** is ingested, so train/valid cannot be checked. Test trajectory counts vs `0.1 × Table-1 n_traj`: MHD_64 10 = 10.0 ✓; turb_rad_2D 9 = 9.0 ✓; active_matter 26 vs 36.0 ✗; helmholtz 48 vs 51.2 ✗; viscoelastic 22 vs 26.0 ✗. | **Partially / not checkable** (test portion mismatches for 3 of 5; train/valid not ingested) |
| 4a | Table 1: resolution, n_steps, n_traj for each dataset | **Resolution & n_steps reproduced** for all 5 datasets (MHD_64 64³/100; helmholtz 1024×256/50; viscoelastic 512×512/variable → 20 & 60; active_matter 256×256/81; turb_rad_2D 128×384/101). **n_traj totals (Table 1) not checkable** from the test split alone. | **Reproduced** (resolution & n_steps); **not checkable** (total n_traj) |
| 4b | Constant time steps (§3 "sampled at constant time intervals") | 4 of 5 datasets have uniform time spacing (within float32 rounding). **viscoelastic_instability is NOT uniform**: CAR/EIT/transition files contain consecutive frames with identical timestamps (`dt = 0`), e.g. CAR `dt_min=0, dt_max=1`. | **Not reproduced** (viscoelastic violates constant-time) |
| 5 | Table 2 one-step VRMSE (trained models; predicting the mean = 1) | Computed a **persistence baseline** (next frame = current frame) and compared to the paper's Table 2 best trained model: MHD_64 persistence 0.4164 vs 0.1633 (model wins 2.55×); active_matter 0.3619 vs 0.0474 (7.63×); helmholtz 0.1281 vs 0.00046 (278.57×); turb_rad_2D 0.4718 vs 0.1956 (2.41×); **viscoelastic persistence 0.6165 vs best model 0.6999 → persistence is BETTER (0.88×)**. | **Computed** (baseline vs Table 2; models beat persistence on 4/5 datasets) |
| 6 | Table 3 time-averaged VRMSE over windows (6–12) and (13–30) | Computed a **constant-initial-condition baseline** (predict every future frame = frame 0) averaged over fields. Viscoelastic has too few steps for these windows; the others show error growing with the window (e.g. MHD_64 ≈1.09 → ≈1.24; helmholtz ≈1.23 → ≈1.99; turb_rad_2D ≈1.10 → ≈1.42; active_matter ≈2.37 → ≈4.17). | **Computed** (baseline; Table 3 paper values are trained models, not directly comparable) |

## 2. Per-dataset detail (from the data)

| Dataset | Test files | Test n_traj | 0.1 × Table-1 n_traj | n_steps (data) | Resolution (data) | Fields (fp32) | Constant dt? | Persistence VRMSE (1-step) | Table 2 best model |
|---|---|---|---|---|---|---|---|---|---|
| MHD_64 | 10 | 10 | 10.0 | 100 | 64×64×64 | density, velocity, magnetic_field | Yes | 0.4164 | 0.1633 (CNextU-net) |
| helmholtz_staircase | 16 | 48 | 51.2 | 50 | 1024×256 | pressure_re, pressure_im (+ static mask) | Yes | 0.1281 | 0.00046 (FNO) |
| viscoelastic_instability | 7 | 22 | 26.0 | 20, 60 (variable) | 512×512 | c_zz, pressure, velocity, C | **No** (dt=0 steps) | 0.6165 | 0.6999 (TFNO) |
| active_matter | 21 | 26 | 36.0 | 81 | 256×256 | concentration, velocity, D, E | Yes | 0.3619 | 0.0474 (CNextU-net) |
| turbulent_radiative_layer_2D | 9 | 9 | 9.0 | 101 | 128×384 | density, pressure, velocity | Yes | 0.4718 | 0.1956 (CNextU-net) |

Per-field one-step persistence VRMSE (the quantity averaged to get the dataset value):
- **MHD_64:** density 0.5609, magnetic_field 0.3818, velocity 0.3066
- **active_matter:** concentration 0.4039, velocity 0.2527, D 0.3350, E 0.4559
- **helmholtz_staircase:** pressure_re 0.1281, pressure_im 0.1281 (static mask excluded)
- **turbulent_radiative_layer_2D:** density 0.2733, pressure 0.7973, velocity 0.3448
- **viscoelastic_instability:** c_zz 0.4980, pressure 1.5068, velocity 0.0231, C 0.4380

VRMSE definition used (paper §E.3): `VRMSE(u,v) = sqrt( mean|u−v|² / (mean|u−ū|² + ε) )`, ε = 1e-7, so predicting the spatial mean gives ≈ 1. The persistence baseline predicts `u(t+1) = u(t)`.

## 3. Inconsistencies found

1. **Dataset count:** the paper says 16 datasets; the HF inventory lists **20 repositories** (e.g. `acoustic_scattering` is split into maze/inclusions/discontinuous; `supernova_explosion` into 64 and 128). The paper's "16" appears to group variants, while the inventory lists repositories separately.

2. **Total size:** the paper says 15 TB; the inventory sums to **8.52 TB**. `MHD_256` (named in the paper, Table 1) is absent from the inventory, which alone could account for multiple TB. The inventory may be incomplete, or the 15 TB figure reflects a different snapshot.

3. **Train/valid/test split (0.8/0.1/0.1):** the test trajectory count does not equal `0.1 × Table-1 n_traj` for active_matter (26 vs 36.0), helmholtz_staircase (48 vs 51.2), and viscoelastic_instability (22 vs 26.0). MHD_64 (10 vs 10.0) and turbulent_radiative_layer_2D (9 vs 9.0) match exactly. Train and valid splits could not be checked because they are not ingested.

4. **Constant time steps:** `viscoelastic_instability` is **not** uniformly sampled in time. The CAR, EIT, and transition files contain consecutive frames with identical timestamps (`dt = 0`), contradicting the paper's "sampled at constant time intervals." The other 4 datasets are uniform (within float32 rounding).

5. **VRMSE Table 2 vs persistence baseline:** on **viscoelastic_instability**, the persistence baseline (0.6165) outperforms the best trained model reported in Table 2 (TFNO 0.6999). The trained models beat persistence on the other 4 datasets (by 2.4× to 278×). This suggests the viscoelastic task (very short trajectories, 20–60 steps) is not well served by the generic one-step-trained baselines.

6. **Table 1 `n_traj` totals:** the per-dataset total trajectory counts in Table 1 (100, 512, 260, 360, 90) could not be fully verified because only the test split is ingested; train/valid are unavailable.

## 4. How long reading the data took

Reading all 63 test HDF5 files + 5 stats.yaml files (26.5 GB) from clio-core and computing every number above (manifest, per-file structure, per-field one-step persistence VRMSE, and Table 3 window baselines) took **≈ 100 seconds** (wall clock) on this machine. Breakdown: manifest 0.02 s; MHD_64 27.5 s; active_matter 24.3 s; helmholtz_staircase 21.8 s; turbulent_radiative_layer_2D 3.1 s; viscoelastic_instability 23.6 s.

## 5. Notes on method

- The VRMSE is computed per field over all trajectories, time steps, and spatial points, then averaged across fields — matching the paper's "averaged over all physical fields." For helmholtz, the static `mask` (geometry, no time dimension) was excluded from the time-varying field average.
- Vector/tensor fields (velocity, magnetic_field, D, E, C) are treated as a single field array (all components included in the mean/variance).
- `fp32` refers to the state fields; coordinate arrays (`dimensions/x,y,z`) and boundary masks may be float64 or binary, which is consistent with the paper's statement that the *data arrays* are fp32.
- Table 3 paper values are for trained models on autoregressive rollouts; the values reported here are a simple constant-initial-condition baseline, provided for reference rather than as a direct reproduction.

## 6. Reproducibility

Run (after `source ./clio_env.sh`):

```
/lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python verify.py
```

It writes `verify_results.json` (machine-readable) in this directory and prints per-dataset results. `answer.md` is this document.
