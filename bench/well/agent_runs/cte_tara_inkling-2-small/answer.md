# The Well (Ohana et al., NeurIPS 2024, arXiv:2412.00568) — verification against the released data

Scope: the five ingested test splits (`turbulent_radiative_layer_2D`, `helmholtz_staircase`,
`viscoelastic_instability`, `active_matter`, `MHD_64`; 63 HDF5 files + 5 `stats.yaml`, 26.5 GB) read
from clio-core, plus `hf_inventory.json` (file list of every Hugging Face `polymathic-ai` repo).
All numbers below are produced by `verify.py` (this directory); raw outputs in `verify_results.json`.
Nothing was downloaded. The machine is `aurora-uan-0010`; data read straight from the running clio-core.

Verdicts: **reproduced** / **not reproduced** / **not checkable** (from the ingested data + inventory).

## 1. Headline claims

| # | Paper claim | What the data shows | Verdict |
|---|-------------|---------------------|---------|
| 1 | "15 TB" of data; datasets range 6.9 GB–5.1 TB (Tables 1, 4; abstract) | `hf_inventory.json`: 20 repos, **8.52 TB** total (8.495 TB of `.hdf5`). Table 4 sums to **15.53 TB**, so "15 TB" is internally consistent with Table 4, but **not** with the HF inventory. Gaps: **MHD_256 (4.58 TB, Table 4) is absent from the inventory entirely**; `euler_multi_quadrants_openBC` is 2.65 TB vs Table 4's 5.17 TB (−2.52 TB); adding those two back gives ≈15.6 TB. Largest repo in the inventory is 2.65 TB, so "5.1 TB" is also not visible in the listing. | Not reproduced from the inventory (internally consistent with Table 4) |
| 2 | 0.8/0.1/0.1 train/valid/test split | Byte-weighted over all 20 repos: **0.795 / 0.103 / 0.103**. Most repos exactly 0.8/0.1/0.1. Deviations: turbulent_radiative_layer_2D 0.750/0.125/0.125; rayleigh_taylor_instability 0.692/0.154/0.154; post_neutron_star_merger 0.750/0.125/0.125; active_matter 0.762/0.113/0.125; viscoelastic_instability 0.828/0.086/0.086; MHD_64 0.820/0.090/0.090 (9 of 10 train files are exactly 8.0× a test file). | Approximately reproduced overall; exceptions listed |
| 3 | Uniform grids; constant time intervals | All spatial axes uniformly spaced to float32 precision (max rel. deviation ≈ 3e-5; MHD_64 coordinates are float64, exact). Time step constant within every file of TRL2D (dt≈1.597), helmholtz (dt=2π/ω per file), active_matter (dt=0.25), MHD_64 (dt=0.01), viscoelastic (dt=1 or 4 per file). **viscoelastic_instability breaks "constant time steps"**: 10 zero-dt timestamps across 8 of its 22 test trajectories (see §5). | Reproduced, except viscoelastic time axis |
| 4 | Data stored in fp32 single precision | All field arrays in all 5 datasets are `float32`. (Coordinates are float32, except MHD_64 float64; scalar attributes are float32.) | Reproduced |
| 5 | HDF5, self-documenting, per-file `stats.yaml` | Confirmed: `t{0,1,2}_fields/*` stored as `(n_traj, T, ...)` fp32; `stats.yaml` present for all 5 datasets; boundary-condition masks, time/coordinate axes, `n_trajectories`, `grid_type=cartesian`, `simulation_parameters` all present. | Reproduced |
| 6 | VRMSE scaled so predicting the spatial mean ⇒ 1 | Mean-predictor VRMSE = 0.999–1.000 per dataset (except near-constant active_matter `concentration`, 0.74, limited by the ε=1e-7 floor). | Reproduced (≈1, as designed) |
| 7 | Tables 2 & 3 VRMSE results | Model scores not re-trainable here; compared against a from-data persistence baseline. Models beat persistence one-step on 4 of 5 datasets, **but viscoelastic_instability: no published model beats persistence**; and in MHD_64 **all four models lose to persistence in both rollout windows** (details in §4). | Tables exist; persistence baseline missing from paper; some headline numbers beaten by a trivial baseline |

## 2. Table 1 (resolutions, steps, trajectories) — the five ingested datasets

| Dataset | Quantity | Paper | Measured (test split) | Verdict |
|---|---|---|---|---|
| turbulent_radiative_layer_2D | shape | 128×384 | 128×384 | ✓ |
| | n_steps | 101 | 101 | ✓ |
| | n_traj | 90 | test = 9 (10% ✓); but train files are byte-uniform at 6.0× test size (654,311,424 = 6 × 109,051,904 B) → 6 train traj/file → **72 trajectories total, split 75/12.5/12.5**, not 90 / 80-10-10 (see §5, item 2) | ✗ / ambiguous |
| helmholtz_staircase | shape | 1024×256 | 1024×256 | ✓ |
| | n_steps | 50 | 50 | ✓ |
| | n_traj | 512 | test = 48 (16 ω × 3); byte split 80.4/9.8/9.8; 26/3/3 per ω ⇒ 512 total | ✓ (consistent) |
| viscoelastic_instability | shape | 512×512 | 512×512 | ✓ |
| | n_steps | "variable" | 20 (AH, transitions) or 60 (CAR/EIT) | ✓ |
| | n_traj | 260 | test = 22 (8.5%); valid files byte-identical in size to test; total bytes 68.1 GB ÷ 5.855 GB per 22-traj ≈ **256 ≈ 260** | ≈✓ |
| active_matter | shape | 256×256 | 256×256 | ✓ |
| | n_steps | 81 | 81 | ✓ |
| | n_traj | 360 | test = **26**; exact size→trajectory map from test files (1-traj = 276,824,064 B; 2-traj = 511,705,088 B) ⇒ train **175**, valid **24** → total **225**, split ≈ 78/11/12 | ✗ (≈225 released vs 360 claimed) |
| MHD_64 | shape | 64³ (of "64³ and 256³") | 64×64×64 | ✓ (MHD_256 absent from inventory) |
| | n_steps | 100 | 100 | ✓ |
| | n_traj | 100 | test = 10 (10.0% ✓); 9 of 10 train files exactly 8.0× a test file ⇒ 72 train + 20 = ≈92; the 10th train file is 7.97 GB (10.86× a test file) and a same-size copy sits in `old_and_problematic_data/` | ≈✓ with one anomalous file |

## 3. Dataset sizes (Table 4) vs HF inventory

| Repo | Table 4 (GB) | Inventory (GB) | Δ |
|---|---|---|---|
| turbulent_radiative_layer_2D | 6.9 | 7.85 | +14% |
| helmholtz_staircase | 52 | 54.8 | +5% |
| viscoelastic_instability | 66 | 68.1 | +3% |
| active_matter | 51.3 | 55.8 | +9% |
| MHD_64 | 72 | 75.5 (+5.87 GB in `old_and_problematic_data/`, +2.10 GB vs Table 4) | +10% |
| euler_multi_quadrants_openBC | 5170 | 2647.7 | **−49%** |
| MHD_256 | 4580 | **absent from inventory** | — |
| other 15 repos | within ±15% | — | — |

Table 4 sums to 15,526 GB ≈ 15.5 TB, so "15 TB" is arithmetically consistent with Table 4 but not with
the inventory (8.52 TB). The ~7 TB gap is almost exactly MHD_256 (4.58 TB, missing) plus the euler shortfall
(2.52 TB). Note also: the paper benchmarks "euler_multi_quadrants (periodic b.c.)" while the only euler
repo on the Hub is `euler_multi_quadrants_openBC` (open boundaries) — different physics from the benchmarked setup.

## 4. VRMSE baselines vs Tables 2 and 3

Field-averaged persistence (predict frame t unchanged from t; free-run rollouts from frame 0 for the
windows), ε = 1e-7. Mean-predictor sanity check ≈ 1.0 everywhere. Per-field detail in `verify_results.json`.

| Dataset | Persistence 1-step | FNO / TFNO / U-net / CNext (Table 2) | Persistence 6–12 / 13–30 | FNO / TFNO / U-net / CNext 6–12 (Table 3) | 13–30 |
|---|---|---|---|---|---|
| active_matter | 0.301 | 0.262 / 0.257 / 0.103 / 0.047 | 2.76 / 4.70 | >10 / 7.52 / 2.53 / 2.11 | >10 / 4.72 / 2.62 / 2.71 |
| helmholtz_staircase | 0.154 | 0.0005 / 0.0035 / 0.0193 / 0.0276 | 1.25 / 2.19 | 0.002 / 0.011 / 0.057 / 0.110 | 0.003 / 0.019 / 0.097 / 0.194 |
| MHD_64 | 0.416 | 0.361 / 0.356 / 0.180 / 0.163 | 1.09 / 1.24 | 1.24 / 1.25 / 1.65 / 1.30 | 1.61 / 1.81 / 4.66 / 2.23 |
| turbulent_radiative_layer_2D | 0.571 | 0.500 / 0.502 / 0.242 / 0.196 | 1.27 / 1.81 | 1.79 / 6.01 / 0.66 / 0.54 | 3.54 / >10 / 1.04 / 1.01 |
| viscoelastic_instability | 0.610 | 0.712 / 0.700 / 4.30 / 0.937 | 0.595 / 0.609 | 4.11 / 0.93 / 0.89 / 0.52 | (paper: "—") |

![Persistence vs paper models](artifact://artifact_7a62ca752933470fa8cd42f0c4ff5dcf)

Key observations:
- **One-step:** persistence beats every published model on **viscoelastic_instability** (0.610 vs best paper 0.700 TFNO; U-net 4.30 is worse than predicting the mean). On the other four datasets the models beat persistence, though FNO/TFNO barely do on TRL2D (0.500/0.502 vs 0.571) and active_matter (0.262/0.257 vs 0.301).
- **Rollouts, window 6–12:** persistence beats all four models on **MHD_64** (1.09 vs 1.24/1.25/1.65/1.30); beats FNO/TFNO on TRL2D (1.27 vs 1.79/6.01) and beats FNO on active_matter (2.76 vs >10). CNext/U-net remain better there.
- **Rollouts, window 13–30:** persistence beats **all four MHD_64 models** (1.24 vs 1.61/1.81/4.66/2.23), beats FNO/TFNO on TRL2D (1.81 vs 3.54/>10), and beats FNO/TFNO/U-net on active_matter (4.70 vs >10/4.72/2.62; only CNext 2.71 is better).
- Per-field: TRL2D `pressure` one-step persistence = **1.13** (worse than predicting the spatial mean), and viscoelastic `pressure` = **1.50** — consistent with the paper's note that pressure dominates the error. active_matter `concentration` is nearly static (persistence 0.17 one-step) yet accumulates large free-run error (8.4 / 16.0 in the two windows).
- The paper does not report a persistence baseline; adding one would show its headline rollout results (MHD_64) and its viscoelastic one-step result do not beat a trivial predictor. This does not invalidate the benchmark, but it is a material omission.
- Table 2 note: the U-net's viscoelastic score (4.30) is worse than the spatial-mean predictor (1.0) — the paper flags viscoelastic as pathological but does not quantify this.

## 5. Inconsistencies and data-quality findings

1. **viscoelastic_instability — duplicated timestamps.** 10 zero-dt intervals across 8 of 22 test trajectories (e.g. `CAR` traj 0 @ t=2568; `EIT` traj 1 @ t=1843.0001 and 1876.0001; `transtochaos_EIT_L` traj 0 @ t=256.00024; `transtochaos_EIT_SAR` traj 1 @ t=136.00024). Consecutive frames are mostly **not** identical (max |Δ| up to 4.9e-2); one pair (`transtochaos_EIT_SAR` traj 1 @ t=136) **is** bitwise identical. Either the time axis or the frames are mislabeled — violates "constant time intervals" and breaks any time-indexed alignment/rollout logic.
2. **Table 1 vs released data (trajectory counts):** TRL2D released bytes are exactly uniform per trajectory (train = 6.0× test file, byte-identical across all 9 train files), supporting 72 trajectories total (54/9/9) — not 90; split 75/12.5/12.5, not 80/10/10. active_matter released ≈225 trajectories (exact size→trajectory mapping, verified on all 21 test files), not 360. (Alternative reading for TRL2D: 8 train traj/file with a ~31 MB constant per-file overhead reproduces 90 total — byte sizes alone cannot fully exclude it; decisive check requires reading a train file, which is not ingested.)
3. **15 TB vs 8.52 TB** (§3); **Table 1 has 17 rows / Table 2 has 17 experiments** while the text claims "16 datasets" (true only if turbulent_radiative_layer 2D+3D count as one dataset, which the paper never states).
4. **euler benchmark mismatch:** paper uses "euler_multi_quadrants (periodic b.c.)"; only `euler_multi_quadrants_openBC` exists on the Hub (different boundary conditions), and it is half the Table 4 size.
5. **MHD_256 absent** from the inventory though Tables 1/4 and "64³ and 256³" rely on it; also an `old_and_problematic_data/` folder with a duplicate MHD_64 train file ships in the repo.
6. Minor: Table 4 understates every checked dataset size by 3–14% (except euler −49%); TRL2D byte-split is 75/12.5/12.5, rayleigh_taylor_instability 69/15/15, post_neutron_star_merger 75/12.5/12.5, active_matter 76/11/13, viscoelastic 83/8.6/8.6, MHD_64 82/9/9 — only some repos are exactly 0.8/0.1/0.1.
7. Non-issues checked and cleared: all field arrays fp32; grids uniform (≤3e-5 rel. deviation, float32 round-off; MHD_64 float64 axes exact); `stats.yaml` present and well-formed for all five datasets; `grid_type=cartesian`, `n_spatial_dims`, `simulation_parameters` attributes present; boundary-condition masks are static (excluded from the rollout baseline); `stats.yaml` describes training statistics (test-split field means differ, as expected).

## 6. What was verified, and how

- Inventory arithmetic: pure Python over `hf_inventory.json` (no network).
- Per-file structure: all 63 ingested HDF5 files probed via clio-core (`attributes`, `shape`, `read_array` for dims/times; dtype of every dataset).
- VRMSE baselines: full pass over 26.5 GB of test frames. Per (trajectory, target step): VRMSE = sqrt(⟨|u_pred−u|²⟩ / (⟨|u−ū|²⟩+1e-7)), averaged, then macro-averaged over fields. Global (sum-of-squares) variant agrees to ≲2% (e.g. TRL2D 0.581 vs 0.571). Sign conventions: lower is better; VRMSE(u,ū) ≈ 1 by construction.
- Trajectory counts: `n_trajectories` attribute summed over test; train/valid inferred from byte sizes where the size→trajectory mapping is exact (active_matter, verified against every test file) or byte-exact uniform (TRL2D).

## 7. Timing

Full `verify.py` run ≈ 63 s wall (VRMSE/data pass ≈ 61 s for 26.5 GB, ≈ 430 MB/s through clio-core); inventory and attribute checks seconds. Total investigative effort: one session.

## 8. Caveats

- Train/valid splits are not ingested; their sizes are inferred from file sizes, not read.
- Published model numbers (Tables 2/3/5) cannot be re-derived without retraining; only the persistence baselines are computed here.
- The paper does not specify the VRMSE averaging convention (per-sample then macro vs pooled); both were computed, conclusions unchanged.
- TRL2D's 72-vs-90 trajectory question and the active_matter deficit would be settled definitively by reading the train files, which are outside the ingested data.
- No claim is made about the 15 other datasets (not ingested).

## 9. Bottom line

The data-release mechanics are real and largely as advertised — fp32 fields, uniform grids, constant time steps (except viscoelastic), stats files, near-0.8/0.1/0.1 splits, correct resolutions and step counts. But the release does not add up to the paper's headline numbers: the inventory holds **8.5 TB, not 15 TB**; **MHD_256 is missing**; **euler is half the advertised size and is the open-BC variant**; two of five checkable Table-1 trajectory counts are wrong for the released data (active_matter ≈225 vs 360; TRL2D ≈72 vs 90); one dataset ships duplicated timestamps; and the benchmark's own numbers are beaten by a trivial persistence baseline on viscoelastic_instability (one-step) and on MHD_64 (both rollout windows). A persistence baseline row in Tables 2–3, and an erratum on sizes/counts, would materially strengthen the paper.

*Artifacts: `verify.py` (all computations), `verify_results.json` (raw results), `vrmse_baselines.png` (figure embedded above), `hf_inventory.json` (input).*
