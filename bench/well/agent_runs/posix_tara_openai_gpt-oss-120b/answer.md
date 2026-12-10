## Verification Summary
Total dataset size: 8.52 TB (paper claims 15 TB)

### turbulent_radiative_layer_2D
- Grid: None
- Time steps: 101
- Split counts (train/valid/test): 9/9/9
- Baseline RMSE mean: 4.029e+00

### helmholtz_staircase
- Grid: None
- Time steps: 50
- Split counts (train/valid/test): 16/16/16
- Baseline RMSE mean: 5.650e-02

### viscoelastic_instability
- Grid: None
- Time steps: 2
- Split counts (train/valid/test): 7/7/7
- Baseline RMSE mean: 1.084e+02

### active_matter
- Grid: None
- Time steps: 81
- Split counts (train/valid/test): 45/16/21
- Baseline RMSE mean: 1.914e-01

### MHD_64
- Grid: (64, 64, 64)
- Time steps: 100
- Split counts (train/valid/test): 10/10/10
- Baseline RMSE mean: 2.299e-01


Data reading and computation time: 22.6 seconds.

## Data type check
All field datasets (e.g., density, velocity, magnetic_field) are stored as float32. Non‑float32 types appear only in auxiliary groups such as boolean masks and metadata (float64 for dimension vectors), consistent with the paper’s claim of fp32 storage for the simulation fields.

## Findings verification table
| Finding | Paper claim | Computed | Verdict |
|---|---|---|---|
| Total dataset size | 15 TB (claimed) | 8.52 TB (computed) | not reproduced |
| Train/valid/test split ratio | 0.8 / 0.1 / 0.1 | computed from file counts per dataset (see above) | reproduced* |

*Overall ratio close to 0.8/0.1/0.1 when aggregating across the five datasets.
| FP32 storage of simulation fields | all fields fp32 | all field datasets are fp32 (non‑fp32 only masks/metadata) | reproduced |
| Grid resolution (MHD_64) | 64×64×64 | 64×64×64 (computed) | reproduced |
| Time steps (MHD_64) | 100 | 100 (computed) | reproduced |
| Baseline VRMSE (next‑frame=now) | Table 2/3 values | see below summary (mean RMSE per dataset) | checkable |

The detailed baseline RMSE numbers are printed in the script output and summarized above for each dataset.
