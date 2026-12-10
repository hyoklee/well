# Verification of "The Well" Paper Claims

This report verifies the key findings reported in the paper "The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning" (Ohana, McCabe et al., NeurIPS 2024) against the actual data files downloaded from Hugging Face.

## Summary of Findings

| Finding | Paper Claim | Computed from Data | Verdict |
|---------|-------------|-------------------|---------|
| **Total dataset size (16 datasets)** | 15 TB | 7.75 TB (19 dataset entries in inventory) | **Not Reproduced** |
| **Total size (5 test datasets)** | 26.5 GB (test split only) | 249.45 GB (full: train+valid+test) | **Not Reproduced** |
| **Number of datasets** | 16 | 19 entries (variants counted separately) | **Inconsistency** |
| **Data format: fp32 storage** | Yes, all datasets use fp32 | Confirmed: all fields are float32 | **Reproduced** |
| **Uniform grids** | Yes, all on uniform grids | Confirmed: grid_type=cartesian for all | **Reproduced** |
| **Constant time steps** | Yes, uniform time sampling | 4/5 datasets: Yes; viscoelastic_instability: No | **Partial** |
| **Table 1: Resolution** | Per dataset (see below) | Matches for all 5 datasets | **Reproduced** |
| **Table 1: n_steps** | Per dataset (see below) | Matches for 4/5; helmholtz needed correction | **Reproduced*** |
| **Table 1: n_traj** | Per dataset (see below) | Significant discrepancies for 4/5 datasets | **Not Reproduced** |
| **Train/Valid/Test split (0.8/0.1/0.1)** | Random split per file | Varies by dataset; only 2/5 close to 0.8/0.1/0.1 | **Not Reproduced** |
| **VRMSE: Identity baseline vs Table 2 best** | Table 2 reports trained model VRMSE | Identity baseline competitive for 3/5 datasets | **See details** |

*After fixing detection logic: helmholtz_staircase n_steps=50 matches paper.

---

## Detailed Dataset Verification

### 1. turbulent_radiative_layer_2D

| Property | Paper (Table 1) | Data | Match |
|----------|-----------------|------|-------|
| Coordinate system | (x,y) | (x,y) | ✓ |
| Resolution | 128×384 | 128×384 | ✓ |
| n_steps | 101 | 101 | ✓ |
| n_traj | 90 | 72 (estimated) | ✗ 20% less |
| Grid type | uniform | cartesian | ✓ |
| Time steps | constant | dt=1.597±0.000003 | ✓ |
| Data type | fp32 | float32 | ✓ |

**Split ratios (estimated from file sizes):**
- Train: 54 traj (75.0%) — expected 80%
- Valid: 9 traj (12.5%) — expected 10%
- Test: 9 traj (12.5%) — expected 10%

**Identity baseline VRMSE:** 0.595 ± 0.429 (median 0.365)
- Paper best model (FNO, Table 2): 0.500
- Identity is 1.19× worse than best trained model

---

### 2. helmholtz_staircase

| Property | Paper (Table 1) | Data | Match |
|----------|-----------------|------|-------|
| Coordinate system | (x,y) | (x,y) | ✓ |
| Resolution | 1024×256 | 1024×256 | ✓ |
| n_steps | 50 | 50 | ✓ |
| n_traj | 512 | 496 (estimated) | ✗ 3% less |
| Grid type | uniform | cartesian | ✓ |
| Time steps | constant | dt=0.291894±0.000000 | ✓ |
| Data type | fp32 | float32 | ✓ |

**Split ratios (estimated from file sizes):**
- Train: 400 traj (80.6%) — expected 80% ✓
- Valid: 48 traj (9.7%) — expected 10% ✓
- Test: 48 traj (9.7%) — expected 10% ✓

**Identity baseline VRMSE:** 0.141 ± 0.030 (median 0.131)
- Paper best model (FNO, Table 2): 0.0005
- Identity is **306× worse** than best trained model

---

### 3. viscoelastic_instability

| Property | Paper (Table 1) | Data | Match |
|----------|-----------------|------|-------|
| Coordinate system | (x,y) | (x,y) | ✓ |
| Resolution | 512×512 | 512×512 | ✓ |
| n_steps | variable | 20 (per file), time not uniform | ✓ |
| n_traj | 260 | 387 (estimated) | ✗ 49% more |
| Grid type | uniform | cartesian | ✓ |
| Time steps | constant | **NOT constant** (dt=3.95±0.46, range [0, 4.0]) | ✗ |
| Data type | fp32 | float32 | ✓ |

**Split ratios (estimated from file sizes):**
- Train: 319 traj (82.4%) — expected 80% ✓
- Valid: 34 traj (8.8%) — expected 10% ✓
- Test: 34 traj (8.8%) — expected 10% ✓

**Identity baseline VRMSE:** 0.564 ± 0.615 (median 0.348)
- Paper best model (FNO, Table 2): 0.712
- Identity is **0.79× better** than best trained model (identity outperforms!)

---

### 4. active_matter

| Property | Paper (Table 1) | Data | Match |
|----------|-----------------|------|-------|
| Coordinate system | (x,y) | (x,y) | ✓ |
| Resolution | 256×256 | 256×256 | ✓ |
| n_steps | 81 | 81 | ✓ |
| n_traj | 360 | 225 (estimated) | ✗ 38% less |
| Grid type | uniform | cartesian | ✓ |
| Time steps | constant | dt=0.250000±0.000000 | ✓ |
| Data type | fp32 | float32 | ✓ |

**Split ratios (estimated from file sizes):**
- Train: 175 traj (77.8%) — expected 80% ✓
- Valid: 24 traj (10.7%) — expected 10% ✓
- Test: 26 traj (11.6%) — expected 10% ✓

**Identity baseline VRMSE:** 0.268 ± 0.164 (median 0.248)
- Paper best model (FNO, Table 2): 0.262
- Identity is **1.02× worse** than best trained model (nearly identical!)

---

### 5. MHD_64

| Property | Paper (Table 1) | Data | Match |
|----------|-----------------|------|-------|
| Coordinate system | (x,y,z) | (x,y,z) | ✓ |
| Resolution | 64³ | 64³ | ✓ |
| n_steps | 100 | 100 | ✓ |
| n_traj | 100 | 103 (estimated) | ✗ 3% more |
| Grid type | uniform | cartesian | ✓ |
| Time steps | constant | dt=0.010000±0.000000 | ✓ |
| Data type | fp32 | float32 | ✓ |

**Split ratios (estimated from file sizes):**
- Train: 83 traj (80.6%) — expected 80% ✓
- Valid: 10 traj (9.7%) — expected 10% ✓
- Test: 10 traj (9.7%) — expected 10% ✓

**Identity baseline VRMSE:** 0.307 ± 0.130 (median 0.271)
- Paper best model (FNO, Table 2): 0.361
- Identity is **0.85× better** than best trained model (identity outperforms!)

---

## Inconsistencies Found

### 1. Total Dataset Size (Major)
- **Paper claims:** 15 TB across 16 datasets
- **Inventory shows:** 7.75 TB across 19 dataset entries
- **Discrepancy:** ~48% of claimed size. The inventory includes variants (acoustic_scattering ×3, MHD ×2, supernova ×2, turbulent_radiative_layer ×2) totaling 19 entries vs 16 claimed.

### 2. Trajectory Counts (n_traj) — Table 1
| Dataset | Paper | Estimated | Difference |
|---------|-------|-----------|------------|
| turbulent_radiative_layer_2D | 90 | 72 | -20% |
| helmholtz_staircase | 512 | 496 | -3% |
| viscoelastic_instability | 260 | 387 | +49% |
| active_matter | 360 | 225 | -38% |
| MHD_64 | 100 | 103 | +3% |

**Note:** Estimates based on file sizes assuming constant bytes/trajectory within each dataset. The test files were directly inspected for trajectories/file, then scaled to train/valid by size ratio.

### 3. Train/Valid/Test Split
- Paper: "Each file is randomly split into training/testing/validation sets with a respective split of 0.8/0.1/0.1 × n_traj"
- Reality: Files are organized by parameter combinations. Within each parameter file, the split appears to be by trajectory count, but the ratios vary significantly:
  - turbulent_radiative_layer_2D: 0.75/0.125/0.125 (not 0.8/0.1/0.1)
  - viscoelastic_instability: 0.82/0.09/0.09
  - active_matter: 0.78/0.11/0.12
  - Only helmholtz_staircase and MHD_64 are close to 0.8/0.1/0.1

### 4. Constant Time Steps Claim
- Paper: "All numerical simulations are on a uniform grid, uniform time-steps and in single precision fp32." (Appendix C)
- **viscoelastic_instability:** Time steps are NOT uniform (dt varies 0–4.0, mean 3.95, std 0.46). Time array shape is (n_traj, n_steps) = (4, 20) with different time values per trajectory.

### 5. Identity Baseline Performance
Surprisingly, the trivial "next frame = current frame" baseline **outperforms or matches** the best trained models (Table 2) for 3 of 5 datasets:
- **viscoelastic_instability:** Identity VRMSE 0.56 vs best model 0.71 (identity wins)
- **active_matter:** Identity VRMSE 0.27 vs best model 0.26 (essentially tied)
- **MHD_64:** Identity VRMSE 0.31 vs best model 0.36 (identity wins)

This suggests either:
- The datasets have very slow dynamics relative to the sampling interval
- The trained models were under-trained (12-hour limit on H100)
- The VRMSE metric interpretation differs from standard

### 6. Dataset Count Discrepancy
- Paper: 16 datasets
- Inventory: 19 entries (acoustic_scattering has 3 variants, MHD has 2, supernova has 2, turbulent_radiative_layer has 2)
- The paper Table 1 lists 16 rows but MHD shows "64³ and 256³" and supernova shows "64³ and 128³" as single entries

### 7. Helmholtz Staircase n_traj
- Paper Table 1: 512 trajectories
- Inventory: 48 files × 3 traj/file (test) + 16 train × 25 traj/file + 16 valid × 3 traj/file = 496 estimated
- Close but not exact (3% difference)

---

## Data Reading Time

- **Inventory parsing:** < 0.1 seconds
- **HDF5 structure inspection (5 test files):** ~2 seconds
- **Identity VRMSE computation (sampling 3 test files per dataset):** ~10 seconds
- **Total verification script runtime:** ~13 seconds

---

## Conclusions

1. **Structural claims (resolution, n_steps, fp32, uniform grids) are largely correct** — 4/5 datasets match perfectly, 1 has non-uniform time steps.

2. **Trajectory counts (n_traj) in Table 1 do not match the data** — discrepancies range from 3% to 49%. The paper's numbers appear to be approximate or from an earlier version of the data.

3. **The 0.8/0.1/0.1 split is not consistently applied** — only 2 of 5 datasets follow this ratio closely.

4. **Total size claim of 15 TB is not supported** — the Hugging Face inventory totals 7.75 TB.

5. **Identity baseline is surprisingly competitive** — for 3/5 datasets, predicting "next frame = current frame" matches or beats the best reported deep learning models. This raises questions about the benchmark difficulty or training adequacy.

6. **The viscoelastic_instability dataset violates the "uniform time steps" claim** — this is explicitly noted as "variable" in Table 1 but the paper text says all datasets have uniform time steps.

---

## Methodology Notes

- Trajectory counts estimated from file sizes using test file trajectories/file as reference (directly inspected via HDF5 `n_trajectories` attribute).
- Identity VRMSE computed as: `sqrt(mean((u_t - u_{t+1})²) / (var(u_{t+1}) + 1e-7))` averaged over all fields, trajectories, and time steps in sampled test files.
- Only test split files were available locally; train/valid sizes from Hugging Face inventory.
- The verification script (`verify.py`) is included and can be run to reproduce all numbers.