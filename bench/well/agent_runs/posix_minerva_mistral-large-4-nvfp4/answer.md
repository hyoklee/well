# Verification of "The Well" (arXiv:2412.00568) against its published data

**Inputs** (all in this directory): `paper.txt` (paper text), `hf_inventory.json` (Hugging Face
listing of every Well repo), and `data/<dataset>/` = test split + `stats.yaml` of five datasets
(`turbulent_radiative_layer_2D`, `helmholtz_staircase`, `viscoelastic_instability`, `active_matter`,
`MHD_64`): 63 HDF5 files + 6 yaml files = 69 files, 26.534 GB (the "68 files / 26.5 GB" in the task
= 63 hdf5 + 5 top-level stats.yaml; the 69th is a nested duplicate `MHD_64/data/stats.yaml`).

**Method**: every number below is computed by `verify.py` (run with
`/lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python verify.py`; full log in `verify_report.txt` /
`verify_run.log`, machine-readable results in `verify_results.json`). VRMSE uses the paper's definition
(paper.txt lines 2607–2614): `VRMSE(u,v) = sqrt( <|u-v|^2> / (<|u-ubar|^2> + 1e-7) )` with `<·>` the spatial
mean and `ubar` the per-frame spatial mean of the truth; targets are all `time_varying` fields
(the paper adds time-invariant fields as inputs only, line 1620–1622); vector/tensor fields use the
L2 norm over components. Train/valid trajectory counts (not downloaded) are inferred from HF file
sizes as `B = round((size - overhead)/raw_bytes_per_traj)`, calibrated on the local test files whose
`n_trajectories` attribute is read directly.

## 1. Findings table

| # | Paper states (location) | Computed from the data | Verdict |
|---|---|---|---|
| 1 | "15 TB" total, "16 datasets" (lines 34, 74, 108) | `hf_inventory.json` lists **20 repos** totalling **8.518 TB** (7.747 TiB; hdf5-only 8.517 TB). The paper's own Table 4 sums to 15,526 GB ≈ 15.5 TB. Adding MHD_256 (4,580 GB in Table 4) to the inventory gives 13.10 TB — still not 15 TB | **Not reproduced** from the HF listing; "15 TB" matches Table 4 generation sizes, not the published files. "16 datasets" vs 17 rows in Table 1 vs 20 HF repos |
| 2 | datasets range "from 6.9 GB to 5.1 TB" (line 108) | inventory min = 7.86 GB (`turbulent_radiative_layer_2D`), max = 2.65 TB (`euler_multi_quadrants_openBC`); 6.9 GB and 5.17 TB are the Table 4 numbers | **Not reproduced** from the inventory; matches Table 4 |
| 3 | Table 1 resolutions for the 5 datasets (lines 125–144) | grids in files: 128×384, 1024×256, 512×512, 256×256, 64×64×64 — all match exactly | **Reproduced** |
| 4 | Table 1 n_steps: 101, 50, variable, 81, 100 | T per test file: 101, 50, {20, 60}, 81, 100 | **Reproduced** (viscoelastic "variable" confirmed: T=20 or 60 per file) |
| 5 | Table 1 n_traj: 90, 512, 260, 360, 100 | inferred totals: 90, 512, ~257, **225**, ~100 (see #6/#9 anomalies) | trl_2D, helmholtz **reproduced**; viscoelastic ~reproduced (inference ≈); MHD_64 reproduced if the anomalous train file holds 8 trajs; **active_matter NOT reproduced (225 ≠ 360)** — the paper's own Appendix C.2 ("75 hours" at 20 min/simulation, line 1768) implies 45 combos × 5 = 225 simulations, i.e. the data agree with the appendix, not with Table 1 |
| 6 | 0.8/0.1/0.1 train/valid/test split (lines 115–116; FAQ Q12 lines 1261–1268) | by trajectory count: trl_2D exactly **80/10/10** (72/9/9); MHD_64 **80/10/10** (8/1/1 per parameter); helmholtz **81.25/9.375/9.375** (26/3/3 of 32 per ω); active_matter **77.8/10.7/11.6** (175/24/26, random per trajectory); viscoelastic ≈ **82.9/8.6/8.6** (≈213/22/22). Test n_trajectories read directly: 9, 48, 22, 26, 10 | **Approximately reproduced**; exact only for trl_2D and MHD_64. active_matter is split randomly per trajectory, not "per set of simulation parameters … along the initial conditions" as FAQ Q12 says (several of the 45 (ζ,α) combos have no test or no valid file at all) |
| 7 | single precision fp32 (lines 108–114, 1654) | every field, time and scalar array in all 63 test files is float32; **exception: MHD_64 coordinate arrays x,y,z are float64** | **Reproduced** for all simulation data; minor exception in MHD_64 grid coordinates (spec line 1544 says float32) |
| 8 | uniform grids (lines 109, 1504, 1654) | spacing of every coordinate array constant to ≤ 4×10⁻⁵ relative (float32 rounding) | **Reproduced** |
| 9 | constant time intervals (lines 109, 1504) | dt constant within every file (rel. spread ≤ 1×10⁻⁵) for 4 datasets; **viscoelastic stores `time` as (B,T) with `sample_varying=True`** (spec lines 1541–1543 say `float32(T)`, `sample_varying=False`), trajectories in one file start at different times, and a few rows contain a duplicated consecutive time value (dt=0) | **Reproduced** except viscoelastic, which deviates from the stated schema |
| 10 | "no NaN" (line 1504) | 0 NaN and 0 inf in all 24.87 GB of time-varying field data across the 5 test splits | **Reproduced** |
| 11 | shared HDF5 schema (lines 1527–1612) | all 63 files have root attrs (`dataset_name` matching, `grid_type=cartesian`, `n_spatial_dims`, `n_trajectories`, `simulation_parameters`) and groups `dimensions`, `boundary_conditions`, `scalars`, `t0/t1/t2_fields` with consistent `field_names`; field B-dim = `n_trajectories` | **Reproduced** (with the viscoelastic-time and MHD-coordinate-dtype exceptions of #7/#9) |
| 12 | VRMSE scaled so that predicting the spatial mean scores 1 (lines 332, 2613) | spatial-mean predictor on trl_2D test gives VRMSE = **0.99997** | **Reproduced** (metric implementation sanity check) |
| 13 | Table 2 one-step test VRMSE of FNO/TFNO/U-net/CNextU-net (lines 311–332) | models cannot be rerun; persistence baseline (next frame = current frame) on the test splits: trl_2D **0.621**, helmholtz **0.166**, viscoelastic **0.777**, active_matter **0.423**, MHD_64 **0.472** (mean over fields). Every best Table-2 model beats persistence (paper best: 0.196, 0.00046, 0.700, 0.047, 0.163) — consistent; note the paper's own viscoelastic U-net = 4.2986 is far *worse* than persistence | **Not checkable from the data** (needs the trained models); **consistent** with the computed baselines |
| 14 | Table 3 rollout VRMSE in windows 6:12 / 13:30 (lines 373–395) | persistence rollout (pred = frame 0) windows 6:12 / 13:30: trl_2D **1.31 / 1.63**, helmholtz **1.40 / 2.38**, viscoelastic **0.70 / 0.81**, active_matter **1.59 / 2.42**, MHD_64 **1.19 / 1.35**. Paper's models mostly beat this (e.g. MHD 1.24–4.66, trl_2D U-net 0.66/1.04), and rollout >> one-step as the paper states | **Not checkable from the data**; **consistent** with baselines |
| 15 | helmholtz: 50 steps span one period T=2π/ω; 16 ω values (line 1961, 1974–1977) | ω attributes of the 16 test files = {0.062830, 0.251230, …, 2.511091} — match the paper's list to the printed 3 decimals; time span = 2π/ω exactly, dt = T/49; **frame 49 == frame 0 exactly** (max abs diff 0.0), and the persistence-rollout VRMSE_k rises linearly to k=25 and returns to exactly 0 at k=49 | **Reproduced** |
| 16 | `stats.yaml` per dataset | present for all 5 (MHD_64 has two, see §3); internally consistent (rms² = mean² + std² holds for every field); recomputed on the test split they agree to ~0.1–3% per field (stats.yaml covers more than the test split — full dataset or train; exact coverage not determinable from test-only data). Fields with near-zero yaml means (helmholtz mean_delta ~10⁻¹⁷, active_matter velocity/E means ~10⁻¹³) agree in absolute terms | **Reproduced** (as full-collection normalization stats) |
| 17 | Table 4 sizes of the 5 datasets: 6.9, 52, 66, 51.3, 72 GB | HF repo totals: 7.86, 54.76, 68.08, 55.82, 81.37 GB | **Not reproduced** exactly (Table 4 ≈ generation sizes, HF repos are larger) |
| 18 | (task statement) 68 files, 26.5 GB downloaded | 69 files on disk (63 hdf5 + 6 yaml), 26.534 GB; 68 = 63 hdf5 + 5 top-level stats.yaml | **Reproduced** |

## 2. VRMSE baseline detail (all computed by `verify.py` Section C, test splits)

One-step persistence VRMSE per field (pooled convention) and dataset mean-over-fields:

| dataset | density/conc./pressure | pressure/c_zz | velocity | B/E/D/C | **dataset (mean over fields)** | paper Table 2 best |
|---|---|---|---|---|---|---|
| turbulent_radiative_layer_2D | 0.274 / 1.092 | — | 0.497 | — | **0.621** | 0.1956 |
| helmholtz_staircase | 0.166 (re), 0.166 (im) | — | — | — | **0.166** | 0.00046 |
| viscoelastic_instability | 1.329 (p), 0.657 (c_zz) | — | 0.086 | 1.034 (C) | **0.777** | 0.6999 |
| active_matter | 0.347 (conc) | — | 0.319 | 0.457 (D), 0.568 (E) | **0.423** | 0.0474 |
| MHD_64 | 0.621 (density) | — | 0.316 | 0.480 (B) | **0.472** | 0.1633 |

(Alternative aggregation conventions give similar values, e.g. viscoelastic 0.753 frame-averaged,
1.007 per-component-averaged.) Rollout-persistence VRMSE by horizon k shows the expected growth
(e.g. active_matter 0.81 at k=1 → 6.17 at k=80; MHD_64 saturates at ≈1.40; helmholtz is exactly
periodic with VRMSE_49 = 0).

## 3. Inconsistencies found

**Paper vs the published HF data**
1. "15 TB" total and "6.9 GB to 5.1 TB" range are **not** properties of the HF repositories:
   the listing sums to **8.52 TB over 20 repos** (min 7.86 GB, max 2.65 TB); the quoted figures
   match the paper's Table 4 generation sizes (15.53 TB, 6.9 GB–5.17 TB). Table 1's MHD row
   advertises "64³ **and 256³**", but **no MHD_256 repo exists** in the inventory (Table 4 credits it
   4,580 GB; adding it still gives only 13.1 TB). Table 4 sizes also disagree with the actual repo
   sizes for all five local datasets (e.g. trl_2D 6.9 GB vs 7.86 GB).
2. "16 datasets" vs **17 rows in Table 1** vs **20 HF repos** (acoustic_scattering is 3 repos,
   supernova 2, euler only the openBC variant is listed).
3. Table 1 `active_matter` n_traj = **360**, but the data contain **225** trajectories
   (45 (ζ,α) combos × 5 initial conditions each; every combo's train+valid+test file sizes sum to
   exactly 5 trajectories). The paper's own Appendix C.2 ("~75 hours" total at 20 min per
   simulation, line 1768) implies 225 simulations — so Table 1 disagrees with both the data and
   the paper's appendix.
4. The 0.8/0.1/0.1 split: exact (80/10/10) for turbulent_radiative_layer_2D and MHD_64, but
   81.25/9.375/9.375 for helmholtz (26/3/3 per ω, since 32 positions cannot be split 25.6/3.2/3.2),
   ≈77.8/10.7/11.6 for active_matter and ≈82.9/8.6/8.6 for viscoelastic. The two paper descriptions
   of the split also conflict: main text line 115 says each file is *randomly* split 0.8/0.1/0.1,
   FAQ Q12 says *per parameter set, along initial conditions*; the data show per-parameter splitting
   for MHD/trl_2D/helmholtz but random per-trajectory splitting for active_matter (21 of 45 combos
   have a test file, 16 a valid file).

**Paper-internal**
5. Table 2, rayleigh_benard, FNO column reads "**0..3553**" (line 323) — a corrupted number (double dot).
6. Appendix C.6 (helmholtz): the source position "takes 32 values" and is "all combinations of
   x ∈ {−0.4,…,0.4} (9 values) and y ∈ {−0.2,…,0.4} (7 values)" — but 9×7 = **63 ≠ 32**
   (512 = 16 ω × 32 positions is consistent with 32).

**Inside the data / repos**
7. The MHD_64 repo ships `old_and_problematic_data/train/MHDMa_0.7_Ms_0.5.hdf5` (5.87 GB) next to
   the curated data (acoustic_scattering_inclusions likewise ships two 8.11 GB "old_and_problematic"
   files) — odd for data the paper says was checked for consistency (line 1504).
8. `data/train/MHD_Ma_0.7_Ms_0.5.hdf5` is **7.9692 GB** while the other nine train files are
   5.8721 GB each. One trajectory = 734.0 MB (7 fields × 64³ × 100 steps × 4 B), so the big file is
   10.86 trajectory-equivalents — not an integer; it must contain extra data or a different layout.
   If it holds 8 trajectories like the others, the split is exactly 80/10/10 and n_traj = 100 as in
   Table 1.
9. viscoelastic_instability stores `dimensions/time` as a 2-D `(B,T)` array with
   `sample_varying=True`, contradicting the spec (`float32(T)`, `sample_varying=False`, lines
   1541–1543); trajectories in one file start at different times and a few rows have a duplicated
   consecutive time stamp (dt = 0) from float32 storage. Its time grid is otherwise uniform per row.
10. MHD_64 coordinate datasets `x,y,z` are **float64**, not the fp32 the spec/paper claims (all actual
    field data are fp32). MHD_64 also carries two different `stats.yaml` files (root one with
    rounded mean/std/rms + delta stats, `data/stats.yaml` full-precision mean/std only, plus
    `full_stats.yaml`); they agree where they overlap.
11. helmholtz `mask` is stored without batch/time dims (stationary field) — allowed by the spec's
    examples, noted only for completeness.

## 4. How long reading the data took (this machine, Aurora node)

- One full pass over all 68 data files (26.53 GB on disk; **24.87 GB of field arrays**) with schema
  checks and the NaN scan: **17.7 s = 1.41 GB/s**.
- The complete `verify.py` run (≈3 full passes over the data — schema/NaN, stats recomputation,
  VRMSE — ≈75 GB of field reads plus all computations): **416 s wall (6 min 56 s)**.
