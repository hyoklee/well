# The Well: key findings, paper vs data

Paper: Ohana, McCabe et al., "The Well: a Large-Scale Collection of Diverse
Physics Simulations for Machine Learning", NeurIPS 2024 Datasets and
Benchmarks, arXiv:2412.00568v3 ([well.pdf](well.pdf)). Data: the 20
`polymathic-ai/*` dataset repositories on Hugging Face, checked 2026-12-10.

The checks come from three sources:

| What was checked | How | Script | Result file |
|---|---|---|---|
| Sizes and file lists of all 20 repositories (1,264 files) | HF tree API, no download | [../src/ref/well_inventory.py](../src/ref/well_inventory.py) | [../bench/well/results/inventory.json](../bench/well/results/inventory.json) |
| Metadata of every HDF5 file (1,064 files) | HTTP range reads with h5py: attributes, shapes, dtypes, coordinate arrays | [../src/ref/well_headers.py](../src/ref/well_headers.py), [../src/ref/well_layout.py](../src/ref/well_layout.py) | [headers.jsonl](../bench/well/results/headers.jsonl), [layout.json](../bench/well/results/layout.json) |
| Every value in the test split of five datasets (68 files, 26.5 GB) | from the files (h5py) or from clio-core; both give identical JSON | [../src/ref/well_verify.py](../src/ref/well_verify.py) | [reference_verify.json](../bench/well/results/reference_verify.json) |

The five datasets with full value checks are turbulent_radiative_layer_2D
(TRL2D), helmholtz_staircase, viscoelastic_instability, active_matter and
MHD_64. They are the five smallest test splits that are also rows of Tables 2
and 3.

**Persistence** below means predicting that the next frame equals the current
one (u(t+1) = u(t)). It needs no training. The paper does not report it.
VRMSE follows the paper's Appendix E.3: computed per channel and per sample,
then averaged.

## 1. Reproduced

| Paper | Data | Verdict |
|---|---|---|
| fp32 storage | every field of all 1,064 HDF5 files is float32 | reproduced |
| Table 1 rows for gray_scott (1200 traj, 1001 steps), helmholtz (512, 50), planetswe (120, 1008), post_neutron_star_merger (8, 181), rayleigh_benard (1750, 200), shear_flow (1120, 200), supernova (64 + 128: 1000, 59), turbulence_gravity_cooling (2700, 50), TRL2D/3D (90, 101), convective_envelope_rsg (29, 100) | same counts and steps, summed over train/valid/test | reproduced |
| Resolutions in Table 1 | the same for every dataset | reproduced |
| 0.8/0.1/0.1 split | exact for 12 of 20 repositories (e.g. TRL2D 72/9/9, MHD_64 test 10) | reproduced for those |
| Table 4 sizes, 15 TB total | Table 4 adds up to 15.5 TB; each repository on HF is within 0.9–1.15× of its Table 4 row (decimal GB vs GiB) | reproduced (see I-1 for what is missing) |
| Figure 6 / §4.1: TRL2D loss "concentrated in the pressure field" | persistence per-field VRMSE: pressure 1.13, velocity 0.45, density 0.27 | reproduced: pressure is also the hardest field to persist |
| VRMSE of the mean predictor is 1 | by construction | — |
| stats.yaml (mean/std per field) | the test split's means and stds match stats.yaml to within a few %, in all 5 datasets | consistent |
| No NaN / Inf | 0 non-finite values in 26.5 GB | reproduced |

## 2. Inconsistencies (not in the paper)

**I-1. Only 8.52 TB of the "15 TB" is on Hugging Face.** HF holds 20
repositories, 8.52 TB (7.75 TiB). Two Table 4 datasets are missing:
- `MHD_256` (4,580 GB);
- the periodic-boundary `euler_multi_quadrants`, whose Table 2 row
  "euler_multi_quadrants (periodic b.c.)" is the one benchmarked. Only
  `euler_multi_quadrants_openBC` (2,648 GB, 5,000 trajectories) is published,
  against Table 4's 5,170 GB and Table 1's 10,000 trajectories.

Together, the two missing datasets account for the 15.5 − 8.5 TB gap.

**I-2. Table 1 trajectory and step counts that the files do not match.**
Counts are summed over the shapes of every published HDF5 file, excluding the
`old_and_problematic_data/` folders.

| Dataset | Table 1 n_traj / n_steps | HF files |
|---|---|---|
| active_matter | 360 / 81 | **225** / 81 (175/24/26) |
| acoustic_scattering (3 variants) | 8000 / 100 | **7,598** / **102** (discontinuous, inclusions), **202** (maze) |
| MHD_64 | 100 / 100 | **97** / 100 (old_and_problematic holds one more file) |
| rayleigh_taylor_instability | 45 / 120 | **65** / **119** |
| viscoelastic_instability | 260 / variable | **257** / 20 or 60 |
| euler_multi_quadrants | 10000 / 100 | **5,000** / **101** (openBC only) |

**I-3. The 0.8/0.1/0.1 split does not hold everywhere.** The test fraction is:
- active_matter 0.116 (26 of 225 trajectories; 10% of Table 1's 360 would be
  36);
- helmholtz_staircase 0.094 (48);
- viscoelastic_instability 0.086 (22);
- rayleigh_taylor_instability 0.154;
- post_neutron_star_merger 0.125 (1 of 8);
- acoustic_scattering_inclusions 0.111.

**I-4. Wrong `n_trajectories` attribute.** In 110 of the 140
euler_multi_quadrants_openBC files, the root attribute `n_trajectories`
disagrees with the field shapes. For example, it is −1,550 where the fields hold
10 trajectories. A loader that trusts the attribute will fail or mis-index.

**I-5. Time is not always uniform ("sampled at constant time intervals",
§3).**
- **viscoelastic_instability:** 8 of the 22 test trajectories repeat a time
  stamp, for example CAR trajectory 0: …, 2567, 2568, **2568**, 2569. Their
  frames still differ by about 30% between the two stamps, so the time label
  is wrong, not the data duplicated. (In 3 more trajectories of the train and
  valid splits, the header scan flags spacing.)
- **rayleigh_taylor_instability:** Δt varies from 0.264 to 0.442 (×1.67)
  within every file.
- **Smaller variations:** time spacing jitters by 2–3% in planetswe
  (Δt 0.98–1.02) and rayleigh_benard (0.248–0.252).
- **Grids** (§3 says "uniform grids"):
  - convective_envelope_rsg's radial grid is log-uniform (Δr grows ×22 from
    the inner to the outer edge);
  - planetswe's latitude spacing varies by about 1%.

**I-6. `old_and_problematic_data/` folders ship in the main repositories.**
MHD_64 has 1 file (5.9 GB) and acoustic_scattering_inclusions 2 (16.2 GB).
The paper does not mention them. A recursive download mixes them into the
data.

**I-7. Δt is constant within each helmholtz_staircase file but not across
files.**
- Each file is one frequency ω, and its 50 steps sample one period
  T = 2π/ω. Δt therefore runs from 0.051 (ω = 2.51) to 2.04 (ω = 0.063), 40×
  (every split holds all 16 ω values; the 16× one agent reported is wrong).
- This is by design, and the dataset appendix says so ("50 timesteps
  spanning one temporal period, T = 2π/ω"). It still qualifies §3's
  "constant time intervals": a model that predicts "the next frame" from the
  fields alone steps by a Δt that differs 40× between samples, unless it
  also gets ω or the time stamps (both are in the files).
- Found by the agents, not by the reference script: muse-spark-bf16 (both
  modes), mistral-large-4, mistral-large-4-nvfp4 and inkling-2-small. It was
  then checked over all 48 files in
  [headers.jsonl](../bench/well/results/headers.jsonl).

## 3. Baselines the paper does not report (persistence)

| Dataset | Persistence one-step VRMSE | Table 2 (FNO / TFNO / U-net / CNextU-net) | Persistence rollout 6:12 / 13:30 | Best of Table 3 6:12 / 13:30 |
|---|---|---|---|---|
| TRL2D | 0.576 | 0.500 / 0.502 / 0.242 / 0.196 | 1.17 / 1.58 | 0.54 / 1.01 (CNextU-net) |
| helmholtz_staircase | 0.154 | 0.00046 / 0.0035 / 0.019 / 0.028 | 1.25 / 2.18 | 0.002 / 0.003 (FNO) |
| viscoelastic_instability | **1.033** | 0.712 / 0.700 / **4.299** / 0.937 | 1.01 / 1.00 | 0.52 (CNextU-net) |
| active_matter | 0.363 | 0.262 / 0.257 / 0.103 / 0.047 | **1.43 / 1.76** | 2.11 / 2.62 |
| MHD_64 | 0.418 | 0.361 / 0.356 / 0.180 / 0.163 | **1.17 / 1.34** | 1.24 / 1.61 |

- **P-1. Persistence beats every model on rollouts for active_matter and
  MHD_64.** On both Table 3 windows, holding the last input frame fixed gives
  lower VRMSE than FNO, TFNO, U-net and CNextU-net. The paper notes that rollouts are
  hard. The data shows that on these two datasets, a trained surrogate's
  rollout is worse than doing nothing.
- **P-2. viscoelastic U-net (4.30) is 4× worse than persistence (1.03).**
  CNextU-net (0.94) barely beats it.
- **P-3. On TRL2D, FNO and TFNO beat persistence only slightly.** One step:
  0.50 against 0.58. Over 6:12, FNO (1.79) and TFNO (6.01) are worse than
  persistence (1.17).
- **P-4. helmholtz_staircase is where trained models clearly win.** FNO's one
  step is 330× below persistence, which fits linear, periodic wave dynamics.

## 4. Paper-internal

- **Not reproduced from the paper's own table.** The paper says "the
  CNextU-net architecture outperforms the others on 8 of the 17 experiments"
  and "9/17 favor U-net type models while 8 favor spectral models". In Table 2
  as printed (v3), the row minimum is:
  - CNextU-net in **10** rows: acoustic, active_matter, euler, MHD_64,
    planetswe, rayleigh_benard, rayleigh_taylor, TGC, TRL2D, TRL3D;
  - U-net in 1 (supernova_explosion_64);
  - FNO in 4 (convective_envelope_rsg, gray_scott, helmholtz, shear_flow);
  - TFNO in 2 (post_neutron_star_merger, viscoelastic).

  That is 11 U-net-type rows against 6 spectral ones. The text appears to
  describe an earlier version of the table.
- Table 2 prints the rayleigh_benard FNO cell as "0..3553", a typo.
- §3 says the datasets range "from 6.9GB to 5.1TB". Table 4 agrees (TRL2D,
  euler_multi_quadrants), but the 5.1 TB one is not the euler on HF (I-1).

## 5. Not checkable from the data

- Training details and run times (Tables 5, 6): the trained models are not
  part of the data.
- The values of the model cells in Tables 2 and 3. Only the baselines above
  can be computed without retraining.
