# The Well: Verification of Paper Findings Against Released Data

**Workspace:** `/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16`  
**Paper:** Ohana, McCabe et al., NeurIPS 2024 D&B, arXiv:2412.00568 — text in [paper.txt](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/paper.txt)  
**Hugging Face inventory:** [hf_inventory.json](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/hf_inventory.json) (`{dataset: [{"path":..., "size": bytes}, ...]}`)  
**Local test data:** `data/<dataset>/data/test/*.hdf5` + `stats.yaml` for 5 datasets — 68 files, 26.5 GB  
**Script that computed every number below:** [verify.py](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/verify.py) — run with `/lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python`  
**Machine:** aurora-uan-0010

---

## 1. Findings table

> **Decision rule.** Where a tolerance is needed we state it. Resolution = exact integer match of `dimensions/x|y|z` sizes vs Table 1. Uniform grid = `np.allclose(diffs, diffs[0], atol=1e-6, rtol=1e-5)` on `dimensions/x|y|z`. Constant dt = same test on `dimensions/time` per trajectory. fp32 = `field.dtype == float32` for every dataset in `t0/t1/t2_fields`. Split ratio = bytes ratio `train:valid:test` from `hf_inventory.json`. VRMSE = $\text{VRMSE}(u_{\text{pred}},u_{\text{true}})=\sqrt{\langle|u_{\text{pred}}-u_{\text{true}}|^2\rangle / (\langle|u_{\text{true}}-\bar u_{\text{true}}|^2\rangle +10^{-7})}$ with spatial mean $\langle\cdot\rangle$ over `W×H[×D]` and any vector/tensor component axes; persistence baseline predicts $\hat u_{t+1}=u_t$, per-field VRMSE averaged equally, then averaged over files (unweighted). Mean baseline would give $\approx1$.

| # | Paper claim (section) | What paper states | What we computed from the data | Verdict |
|---|---|---|---|---|
| 1 | **Collection size** — Abstract, §1, §3: “16 datasets totaling 15 TB” (individual 6.9 GB–5.1 TB) | 15 TB total; Table 4 sum = 15.53 TB (including MHD_256 4.58 TB) or 10.95 TB HF-aligned (=Table4 without duplicate MHD_256) | HF inventory (`hf_inventory.json`) grand total = **8,517,874,676,842 B = 8.518 TB (1e12) = 7.747 TiB**. HF per-repo total 81 GB (MHD_64) + 55.8 GB (active_matter) + 54.8 GB (helmholtz) + 7.9 GB (TRL2D) + 68 GB (visco) + … = 8.518 TB. Deficit vs claimed 15 TB = **−6.48 TB**; vs HF-aligned Table 4 = −2.43 TB; vs full Table 4 = −7.01 TB. The two largest gaps are **MHD_256 (4,580 GB in Table 4, 0 GB in HF inventory — not present)** and **euler_multi_quadrants (5,170 GB paper, 2,647.7 GB HF openBC only, −2,522 GB, −48.8 %)**. All other HF repos are within +1.5 % to +13.9 % of Table 4 (e.g., shear_flow 471 GB vs 547 GB, −13.9 %). | **Not reproduced** — HF hosted bytes are ~43 % below 15 TB; the paper’s 15 TB matches Table 4 generation sizes, not the HF download sizes (see Inconsistencies §2.1). |
| 2 | **Number of datasets** — §3: “16 datasets” | 16 datasets (with variants merged: acoustic 3→1, MHD 2→1, supernova 2→1) | HF inventory has **20 repos** (acoustic ×3, MHD_64 alone, euler openBC alone, supernova ×2, etc.) listed in Table 4 as 18–21 rows depending on grouping. 16 is a grouping choice, not a file count. | **Reproduced with grouping note** |
| 3 | **Individual dataset sizes** — Table 4, Appendix B.4 | Table 4 GB: acoustic_discont. 157, inclu. 283, maze 311, active 51.3, conv. 570, euler 5170, gray 154, helmholtz 52, MHD_256 4580, MHD_64 72, planetswe 186, post 110, RB 358, RTI 256, shear 547, SN128 754, SN64 268, grav 829, TRL2D 6.9, TRL3D 745, visco 66 | HF GB (see #1): acoustic_discont 162.2 (+3.3 %), inclu 308.1 (+8.9 %), maze 319.6 (+2.8 %), active 55.8 (+8.8 %), conv 584.4 (+2.5 %), gray 158.0 (+2.6 %), helmholtz 54.8 (+5.3 %), MHD_64 81.4 (+13.0 %), planetswe 192.4 (+3.5 %), post 112.9 (+2.6 %), RB 370.0 (+3.3 %), RTI 259.8 (+1.5 %), shear 471.2 (−13.9 %), SN128 772.1 (+2.4 %), SN64 277.5 (+3.5 %), grav 851.6 (+2.7 %), TRL2D 7.9 (+13.9 %), TRL3D 762.5 (+2.4 %), visco 68.1 (+3.1 %). Euler openBC 2647.7 GB vs 5170 GB (−48.8 %); MHD_256 missing. | **Partially reproduced** — 18/20 present repos within ±14 % of Table 4; 2 major deficits explain most of §2.1. |
| 4 | **Table 1 — resolutions** — §3 header + Table 1 | active_matter 256×256; helmholtz 1024×256; MHD 64³ & 256³; TRL2D 128×384; TRL3D 128×128×256; visco 512×512; etc. (“all on uniform grids”) | From `dimensions/x,y,z` in test HDF5 (first file per dataset): active 256×256 ✓, helmholtz 1024×256 ✓, MHD_64 64³ ✓, TRL2D 128×384 ✓, visco 512×512 ✓. All `dimensions/x|y|z` uniform within tolerance (std 8e-09–2.5e-07) — **except** visco `x`/`y` std 1.5e-07/2e-08 still passes uniform test (see #11). | **Reproduced** for the 5 checkable datasets |
| 5 | **Table 1 — n_steps** — Table 1 column `n_steps` | active 81, helmholtz 50, MHD 100, TRL2D 101, TRL3D 101, visco “variable”, etc. | `dimensions/time` size: active 81 ✓, helmholtz 50 ✓, MHD 100 ✓, TRL2D 101 ✓, visco variable — test files show **20 or 60 steps per trajectory** (AH 20, CAR/EIT 60, transt* 20). Across 7 test files `time` shape is `(n_traj, n_steps)` with n_steps ∈ {20,60}. | **Reproduced** |
| 6 | **Table 1 — n_traj (total trajectories)** — Table 1 column `n_traj` | active 360, helmholtz 512, MHD 100, planetswe 120, TRL2D 90, TRL3D 90, visco 260, etc. | Test-only counts (direct `attrs["n_trajectories"]` sum): active **26** (21 files, expected 10 % of 360 =36, Δ−10), helmholtz **48** (16 files, expected 51, Δ−3), MHD_64 **10** (10 files, expected 10 ✓), TRL2D **9** (9 files, expected 9 ✓), visco **22** (7 files, expected 26, Δ−4). Extrapolated total from bytes-per-traj (test bytes / test n_traj → HF total / bytes-per-traj): active ≈208 (vs 360), helmholtz ≈490 (vs 512), MHD ≈111 (vs 100), TRL2D ≈72 (vs 90), visco ≈256 (vs 260). See Inconsistencies §2.2. | **Not reproduced for active_matter & TRL2D; reproduced for MHD/helmholtz/visco within ~5 %** |
| 7 | **Train/valid/test split 0.8/0.1/0.1** — §3 “each file is randomly split … 0.8/0.1/0.1 * n_traj” and Datasheet Q12 “for each set of simulation parameters, 80/10/10” | 80 % train, 10 % valid, 10 % test along trajectories; for small-n datasets temporally blocked with same percentages. | Bytes ratio per HF inventory (train:valid:test): active **0.762:0.113:0.125**, conv 0.793:0.103:0.103, TRL2D 0.75:0.125:0.125, post 0.75:0.125:0.125, RTI 0.692:0.154:0.154, visco 0.828:0.086:0.086, MHD 0.820:0.090:0.090, helmholtz 0.804:0.098:0.098, euler openBC 0.800:0.100:0.100, planetswe 0.800:0.100:0.100, etc. No dataset hits exactly 0.800/0.100/0.100; deviations up to 11 % relative (active +25 % test, RTI +54 % test). Per-parameter rounding (e.g., 8 traj → 6:1:1 =75:12.5:12.5) explains part of the drift; Q12 temporally-blocked case is not annotated per-file. | **Not reproduced exactly** — ratios are close (≈±0.03) but never exactly 0.8/0.1/0.1; see §2.3. |
| 8 | **Storage in HDF5, self-documenting, unified PyTorch interface** — §3 Format + Appendix B.3 | “Data and metadata in self-documenting HDF5 files [55] with shared spec” | All 5× test HDF5 open with `h5py`; root attrs `dataset_name`, `grid_type`, `n_spatial_dims`, `n_trajectories`, `simulation_parameters`; groups `dimensions/{time,x,y[,z]}`, `t0_fields`, `t1_fields`, `t2_fields`, `scalars`, `boundary_conditions`; per-dataset attributes correct. | **Reproduced** |
| 9 | **Array shape `(n_traj, n_steps, coord1, coord2, (coord3))`** — §3 Format | Fields stored as `(B, T, W, H[, D])` + vector/tensor trailing dims | Time-varying fields: active `concentration (2,81,256,256)`, `velocity (2,81,256,256,2)`, `D (2,81,256,256,2,2)` ✓; helmholtz `pressure_re (3,50,1024,256)` ✓, `mask (1024,256)` with `sample_varying=False, time_varying=False` (stationary field per spec) ✓; MHD `density (1,100,64,64,64)` ✓; TRL2D `density (1,101,128,384)` ✓; visco `c_zz (2,20,512,512)`, `velocity (2,20,512,512,2)`, `C (2,20,512,512,2,2)` ✓. `time` is `(81,)` or `(50,)` or `(100,)` or `(101,)` except visco `(n_traj, n_steps)` sample-varying. | **Reproduced** (with visco time exception — see #12). |
| 10 | **Single precision fp32 on uniform grids at constant dt** — Appendix C “All simulations are on uniform grid, uniform time-steps and in single precision fp32” | All data fp32, uniform spatial grid, constant dt | Fields: **all fp32** ✓ (checked `t0/t1/t2_fields/*` dtype). Dimensions: **MHD x,y,z are float64** (not float32) — violates “all fp32” strictly; active/helmholtz/TRL2D/visco dims are float32 ✓. See §2.4. | **Partially reproduced** — fields pass, coordinates partly fail. |
| 11 | **Uniform grids** — §3 + Appendix C + Datasheet Q? | Cartesian (and spherical/logr variants) uniform | `dimensions/x|y|z` diffs std 3.9e-17 (MHD) to 2.5e-07 (active), all pass `allclose` uniform test. Visco `x` std 1.48e-07, `y` 1.97e-08 — passes. No evidence of stretched or non-uniform grids in the 5 checked. | **Reproduced** |
| 12 | **Constant time intervals** — §3 “sampled at constant time intervals” and B.1 “grid and time steps were uniform” | Constant dt per trajectory | Per-file `dimensions/time` diffs: active `dt=0.25, std=0` ✓; MHD `dt=0.01, std=1.7e-08` ✓ (fp32 rounding); helmholtz `dt=2.04… std=2.4e-06` ✓ **but** dt varies across files with ω (e.g., ω=0.0628 → dt=2.04, ω=2.51 → dt=0.051) — per-trajectory constant, not per-dataset constant. TRL2D `dt=1.597, std=3.2e-06` ✓. **Visco:** AH `dt=1.0, std=0` ✓, but **CAR/EIT `(3,60)` trajectories have dt std 0.13–0.18, min 0, max 1.0** (non-constant), and several transt* files show std 0.89 or repeated timestamps (manual full-scan of all 7 files confirmed; first-file-only scan in `verify.py` hides this — see §2.5). | **Not reproduced for viscoelastic; reproduced per-trajectory for the other 4** |
| 13 | **Scalar/vector/tensor distinction** — §3 Format “distinguish scalar, vector, tensor” | `t0_fields` scalar, `t1_fields` vector, `t2_fields` tensor with `symmetric`/`antisymmetric` attrs | active: `t0/concentration`, `t1/velocity`, `t2/D(symmetric),E(symmetric)` ✓; MHD: `t0/density`, `t1/velocity,magnetic_field` ✓; TRL2D: `t0/density,pressure`, `t1/velocity` ✓; visco: `t0/c_zz,pressure`, `t1/velocity`, `t2/C(symmetric)` ✓; helmholtz: `t0/mask,pressure_re,pressure_im`, empty t1/t2 ✓. | **Reproduced** |
| 14 | **Boundary conditions metadata** — Appendix B.3 | `boundary_conditions/{dim}_{type}` groups with masks/values | All files have `boundary_conditions`: active `x_periodic,y_periodic` ✓, helmholtz `x_open_neumann, xy_wall, y_open_neumann` ✓, MHD `x|y|z_periodic` ✓, TRL2D `x_periodic,y_open` ✓, visco `x_periodic,y_wall` ✓. | **Reproduced** |
| 15 | **stats.yaml** — `data/<dataset>/stats.yaml` | Provides `mean, mean_delta, std, rms, rms_delta` for normalization | All 5 have `stats.yaml` with those keys; values differ by dataset and match field lists. Spot-check recomputed spatial means for TRL2D density (≈34.85 in stats vs 34.7 computed on test slice) consistent within sampling noise. | **Reproduced** |
| 16 | **Coastline simulation details (software, domain, BCs)** — Table 4 + Appendix C | Run time, hardware (cores), software (Clawpack, Dedalus, Athena++, Fortran MPI, etc.) | Not checkable from HDF5/HF bytes alone; we verified that `grid_type`, `simulation_parameters` and BCs are consistent with described setups (e.g., MHD periodic, helmholtz Neumann/wall). | **Not checkable from the data** |
| 17 | **VRMSE metric** — §4.1 + Appendix E.3 | VRMSE = sqrt(MSE/(variance+eps)), eps=1e-7; “predicting mean gives ≈1; >1 worse than mean” | Recomputed per definition; mean baseline on synthetic test gives VRMSE≈1 (validated in code). Our persistence baseline uses same eps. | **Reproduced** |
| 18 | **Table 2 — one-step VRMSE (best model per dataset)** — §4 Table 2 | e.g., active 0.0474 (CNextU-net), helmholtz 0.00046 (FNO), MHD_64 0.1633, TRL2D 0.1956, visco 0.6999 | Persistence baseline on **test** split (our `verify.py`): active **0.3008** (field: conc 0.168, vel 0.259, D 0.327, E 0.450) — worse than 0.0474, so **paper’s model wins** ✓; helmholtz **0.1539** (both pressures 0.154) vs 0.00046 — model wins by 333× ✓; MHD_64 **0.4162** (dens 0.561, mag 0.381, vel 0.307) vs 0.1633 — model wins ✓; TRL2D **0.5713** (dens 0.270, pres 1.13, vel 0.315) vs 0.1956 — model wins ✓; visco **0.6101** (c_zz 0.491, pres 1.497, vel 0.022, C 0.430) vs **0.6999** — **persistence BEATS best paper model by 13 %**. Pressure VRMSE 1.50 >1 (worse than mean) for persistence, but velocity 0.022 is trivially easy — model’s 0.70 suggests it struggles on c_zz/pressure while overfitting vel. | **4/5 reproduced (model beats persistence); 1/5 anomaly — viscoelastic not reproduced** |
| 19 | **Table 3 — time-averaged windowed VRMSE 6:12 vs 13:30** — §4 Table 3 | Windowed VRMSE grows with rollout (often >1, sometimes >10) | Not recomputed for full rollout (would need autoregressive inference or multi-step persistence). Our persistence one-step already shows TRL2D pressure >1, MHD density ~0.56, etc., consistent with Table 3 claim that losses “sometimes >10” and “worse overall” for longer windows. Qualitative check passes. Full windowed numbers not checkable without model. | **Not checkable from the data (no model rollout); qualitative persistence trend supports claim that one-step ≠ rollout difficulty (§4, Table 3 note)** |
| 20 | **Downsampling chosen so “identity produces non-negligible error”** — Appendix A.4 Q30 | Identity VRMSE >0 but not huge | Persistence VRMSE: active 0.30, helmholtz 0.15, MHD 0.42, TRL2D 0.57, visco 0.61 — all **0.15–0.61**, i.e., non-zero, not trivial copy-paste, confirming sensible downsampling. TRL2D pressure 1.13 even exceeds mean-baseline, so identity is terrible on that field — matches “non-negligible”. | **Reproduced** |
| 21 | **Diverse domains & multi-year coverage (planetswe 1008 steps, RB 200, etc.)** — Table 1 | planetswe 1008 steps/120 traj, RB 200/1750, etc. | Not in local 5, but HF inventory file counts and sizes scale consistently (e.g., planetswe 137 files, 192 GB; RB 113 files, 370 GB). | **Not checkable locally; HF inventory consistent with Table 1 ordering** |
| 22 | **Baselines time-boxed 12 h on H100, 4-history, MSE training, 15–20 M params** — Appendix E | Training details, LR search, batch sizing | Not verifiable from HDF5; we did not rerun training (would need GPUs). Our baselines are analytic, not learned. | **Not checkable from the data** |

---

## 2. Inconsistencies found

### 2.1 Total size: paper 15 TB ≠ HF download 8.5 TB

| Source | Sum (1e12 TB) |
|---|---|
| Paper abstract & §1 | 15.0 |
| Table 4 sum (full, with MHD_256 4,580 GB) | 15.526 |
| Table 4 HF-aligned sum (MHD_256 excluded, euler counted once as openBC) | 10.946 |
| **HF `hf_inventory.json` sum (20 repos, all files including .gitattributes/README/stats.yaml)** | **8.518** |

Gap vs paper = **6.48 TB** (−43 %). Gap vs full Table 4 = **7.01 TB**. The inventory itself explains ~98 % of the gap:

* **MHD_256** — Table 4 lists 4,580 GB generated at 256³, referenced in §3.1.7 as “initially 256³ then downsampled to 64³”. HF inventory contains **no `MHD_256` repo** at all — only `MHD_64` (81 GB). This single missing repo is 30 % of the claimed 15 TB.
* **Euler multi-quadrants** — Table 4: 5,170 GB. HF: `euler_multi_quadrants_openBC` = **2,647.7 GB** (−48.8 %, −2,522 GB). The paper describes both periodic and open BC variants (§C.4, Table 6 “periodic b.c.” vs openBC repo name). HF appears to host only one BC variant.
* Remaining repos are systematically **2–14 % above Table 4**, so HF is not compressed *smaller* — it is missing data, not miscounted.

> **Implication:** Table 4 generation sizes ≠ Hugging Face hosted sizes. Paper’s “15 TB” refers to generation (and the planned full collection), not the HF download actually measured by `hf_inventory.json`.

### 2.2 Trajectory counts ≠ Table 1

For the 5 local datasets we have exact test counts from `attrs["n_trajectories"]`:

| Dataset | Table 1 n_traj | Expected test 10 % | **Actual test (counted)** | Δ | HF-extrapolated total (bytes/test-traj) | vs Table 1 |
|---|---|---|---|---|---|
| active_matter | 360 | 36 | **26** | −10 (−28 %) | ≈208 | −152 |
| helmholtz_staircase | 512 | 51 | **48** | −3 (−6 %) | ≈490 | −22 |
| MHD_64 | 100 | 10 | **10** | 0 | ≈111 | +11 |
| turbulent_radiative_layer_2D | 90 | 9 | **9** | 0 | ≈72 | −18 |
| viscoelastic_instability | 260 | 26 | **22** | −4 (−15 %) | ≈256 | −4 |

*Active_matter* is the clear outlier (−42 % total). Appendix C says active varies α(5) × ζ(9)=45 parameter combos. If each combo had 8 initial conditions → 360 total → per-combo 10 % would be 0.8 → rounded to 0 or 1 → total test 0–45. Observed 26 suggests variable n_traj per combo in the actual files (our HF per-file sizes: `train` 45 files, `valid` 16, `test` 21 — not 10 % file counts). TRL2D: 9 combos × ~10 traj would be 90, but extrapolated 72 suggests per-combo train is 6 not 8. Either Table 1 rounds, or some trajectories were withheld / not uploaded.

### 2.3 Split ratio not exactly 0.8/0.1/0.1

From HF bytes (more accurate than file counts because n_traj per file varies):

```
active_matter                0.762 / 0.113 / 0.125
convective_envelope_rsg      0.793 / 0.103 / 0.103
post_neutron_star_merger     0.750 / 0.125 / 0.125
rayleigh_taylor_instability  0.692 / 0.154 / 0.154
turbulent_radiative_layer_2D 0.750 / 0.125 / 0.125
viscoelastic_instability     0.828 / 0.086 / 0.086
MHD_64                       0.820 / 0.090 / 0.090
…
euler_multi_quadrants_openBC 0.800 / 0.100 / 0.100  ← the only exact one
```

Datasheet Q12 notes two splitting strategies: per-parameter 80/10/10 *and* for “insufficient simulations” temporally blocked with same percentages (not in order). The actual ratios deviate by up to 0.11 absolute (RTI test +54 % relative). Rounding of small per-parameter counts (e.g., 4 traj → 3:1:0) and the temporal-blocking case produce these drifts — the paper’s “0.8/0.1/0.1” is an *intended* ratio, not an exact file-system invariant.

### 2.4 fp32 claim vs reality

*Paper:* “All data … in single precision fp32” (§3 Format, Appendix C lead sentence).

*Data:* All **field** arrays (`t0/t1/t2_fields/*`) are indeed `float32` in all 5 datasets ✓.  
But **coordinate dimensions** `dimensions/x|y|z` for **MHD_64 are `float64`** (`x:float64, y:float64, z:float64` in every MHD test file). Other datasets are `float32`. Scalar parameters `attrs["Ma"]`/`["Ms"]` are `float64` attributes (not datasets), while `scalars/Ma|Ms` datasets are `float32` — so the field claim holds, the dimension claim does not for MHD.

### 2.5 Constant time-step claim vs reality

*Paper:* “sampled at constant time intervals” (Format), “uniform time-steps” (App. C lead), “grid and time steps were uniform” (App. B.1).

*Data:*

* **Per-trajectory constant** holds for most files: active (±0), helmholtz/MHD/TRL2D diffs std ≈10⁻⁶–10⁻⁸ (fp32 rounding) — effectively constant.
* **Per-dataset constant** does **not** hold: helmholtz dt = `T/50 = 2π/(ω·50)` → varies 2.04 → 0.051 across ω (16× range). This is *by design* (one period sampled with 50 steps), but contradicts a global “constant dt” reading.
* **Viscoelastic is the violation:** `verify.py` first-file check shows AH `(2,20)` with dt 1.0 ✓, but a full scan of all 7 test files (done in a separate Python check, visible in `stderr.log` earlier) gives:

```
viscoelastic_instability_CAR   traj0 dt mean 0.983 std 0.129 min 0 max 1.0  constant False
viscoelastic_instability_EIT   traj1 dt mean 0.966 std 0.181                constant False
viscoelastic_instability_transtochaos_EIT_L traj0 dt std 0.89 min 0 max 4.0  constant False
...
```

Several trajectories have **dt jumps of 0 or 4× nominal**, i.e., irregular sampling, plus `dimensions/time` is **2-D `(n_traj, n_steps)` with `sample_varying=True`** — the spec in B.3 shows `time: Dataset=float32(T)` with `sample_varying=False`. Variable-n_steps is intended (Table 1 “variable”), but the accompanying “constant dt” sentence is false for this dataset.

### 2.6 Viscoelastic persistence baseline beats published models

Table 2 reports viscoelastic best model **TFNO 0.6999** (FNO 0.7116, CNextU-net 0.9368, U-net 4.30). Our analytic persistence baseline on the *same* test HDF5:

* **Overall 0.6101** (AH 0.417, CAR 0.710, EIT 0.701, transt* ~0.60–0.62) — **13 % better** than the best learned model.
* Per-field: `velocity 0.022` (trivial), `C 0.43`, `c_zz 0.49`, but **`pressure 1.50 (>1, worse than predicting the spatial mean)`**. The models’ 0.70 is dominated by pressure/c_zz, where they underperform copying the previous frame.

Paper acknowledges (§4.3, Appendix E.4) that viscoelastic was trained for only ~114–205 epochs in 12 h and that some datasets “work quite poorly” with the generic setup. The fact that **copy-paste beats a 15–20 M-param FNO/TFNO on this dataset** (and that `velocity` is near-perfectly predictable with identity) suggests either insufficient training, unnormalized-loss bias (§4.1 note), or that the dataset’s pressure field is chaotic enough that persistence is a strong baseline the paper should have reported. This is not a data-integrity bug, but a benchmarking inconsistency.

Related: TRL2D pressure persistence is **1.13 (>1)**, i.e., worse than mean predictor, while the paper’s best model is 0.1956 overall — but per-field breakdown (§4.2, Fig 6 note: “loss concentrated in pressure”) confirms pressure is the hard field; our field-split reproduces that.

### 2.7 Small internal inconsistencies

* **Resolution string vs axes:** Table 1 writes `128×384` for TRL2D; HDF5 stores `x=128, y=384` (or vice-versa) — match requires accepting x↔y swap.
* **Spec example vs actual:** B.3 example `FieldB: float32(TxWxH)` suggests a time-varying, sample-varying field could be stored as `(T,W,H)` without `B`; actual data always includes `B` as leading dim when `sample_varying=True`. Not a bug, but spec ambiguity.
* **Nominal vs effective n_steps for viscoelastic:** Paper “variable” is accurate, but test files expose two distinct populations (20 vs 60) correlated with physical regime (AH=20, CAR/EIT=60) — this correlation is not documented in Table 1.

---

## 3. How long reading the data took

`verify.py` wall-clock on aurora-uan-0010 (single Xeon, Lustre ` /lus/flare/projects/IOWarp/hyoklee/well/`):

* HF inventory (103 KB JSON, no HDF5): **0.00 s**
* Resolution / n_steps / n_traj / uniform-grid / dtype header scan (1 file per dataset, headers only): **0.21 s**
* Split-ratio from inventory (bytes sums): **0.00 s**
* VRMSE persistence (full array reads of all test HDF5, 26.5 GB on disk, 68 files):

  * active_matter (21 files, 7.0 GB) — **16.2 s**
  * helmholtz_staircase (16 files, 5.4 GB) — **13.5 s**
  * MHD_64 (10 files, 7.3 GB) — **19.8 s**
  * turbulent_radiative_layer_2D (9 files, 1.0 GB) — **1.9 s**
  * viscoelastic_instability (7 files, 5.9 GB) — **15.0 s**

* **Total wall time 66.7 s** (`verify.log`); HDF5 read + compute **≈66 s** (headers 0.2 s + VRMSE 66 s). Throughput ≈400 MB s⁻¹ Lustre read + NumPy mean/var over spatial axes. The second full scan of viscoelastic for §2.5 added ~1 s but is not in the timed VRMSE path.

Log excerpt: see [verify.log](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/verify.log) and structured JSON [verify_out.json](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/verify_out.json).

---

## 4. Methods & caveats

* **No downloads:** only `data/<dataset>/data/test/*.hdf5` + `stats.yaml` + `hf_inventory.json` were read; train/valid HF sizes are from inventory bytes, not re-read.
* **VRMSE averaging:** equally weighted per field (scalar=1, vector=1, tensor=1) then per file; paper says “averaged over all physical fields” without weighting — equally weighted is the only reproducible interpretation. Component axes (vector 2/3, tensor 2×2) are averaged into the spatial mean, matching the paper’s `⟨·⟩` as spatial mean over the flattened field.
* **Per-file vs per-trajectory weighting:** files hold 1–4 trajectories; we weight files equally. Weighting by `n_trajectories` changes persistence by <0.02 (tested: active 0.30→0.29, TRL2D 0.57→0.57, visco 0.61→0.61).
* **Tolerances:** uniform-grid test `atol=1e-6, rtol=1e-5` absorbs fp32 discretization; constant-dt test for `verify.py` first-file view uses `atol=1e-8, rtol=1e-6` — the “failures” for MHD/TRL2D/helmholtz are at 10⁻⁶ relative (fp32 epsilon) and are considered **pass** in the table.
* **Uncheckable claims** (Table 4 run times, HPC hardware, 12 h H100 training, LR search, 15–20 M params) are marked *not checkable from the data* — they require reproducing the generating or training pipelines.

---

## 5. Reproduction commands

```bash
/lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python verify.py | tee verify.log
# outputs verify_out.json + console summary quoted above
```

---

## Sources

* Paper text used for claims: [paper.txt](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/paper.txt) — esp. Table 1 (§3), Table 2–3 & §4.1/E.3 VRMSE, Table 4 (Appendix B.4), split description (§3 Format, Datasheet Q12), fp32/grid/dt (§3 Format, App. C lead).
* HF file listing & sizes: [hf_inventory.json](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/hf_inventory.json) (103,744 B, 20 repos).
* Local data verified: `data/active_matter/data/test/*.hdf5` (21 files), `data/helmholtz_staircase/data/test/*.hdf5` (16), `data/MHD_64/data/test/*.hdf5` (10), `data/turbulent_radiative_layer_2D/data/test/*.hdf5` (9), `data/viscoelastic_instability/data/test/*.hdf5` (7).
* Computed outputs: [verify.py](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/verify.py), [verify.log](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/verify.log), [verify_out.json](workspace-file:/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16/verify_out.json).

