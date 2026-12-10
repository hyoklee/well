# Verification of The Well Dataset

## Findings Table

| Finding | Paper Statement | Computed Value | Verdict |
| :--- | :--- | :--- | :--- |
| Total data size 15 TB | 15 TB | 7.75 TB | Not reproduced |
| Train/Valid/Test split 0.8/0.1/0.1 | 0.8/0.1/0.1 | Varies | Not reproduced |
| Dataset: turbulent_radiative_layer_2D resolution 128x384 | 128x384 | 128x384 | Reproduced |
| Dataset: helmholtz_staircase resolution 1024x256 | 1024x256 | 1024x256 | Reproduced |
| Dataset: active_matter resolution 256x256 | 256x256 | 256x256 | Reproduced |
| Dataset: viscoelastic_instability resolution 512x512 | 512x512 | 512x512 | Reproduced |
| Dataset: MHD_64 resolution 64^3 | 64^3 | 64x64x64 | Reproduced |
| Storage precision fp32 | fp32 | float32 | Reproduced |
| Persistence VRMSE for MHD_64 | Table 2: 0.3605 (FNO) | 0.2382 | Checkable |

## Inconsistencies Found

- **Total Dataset Size**: The paper reports 15 TB, but the Hugging Face inventory totals approximately 7.75 TB.
- **Data Splits**: The paper states a uniform 0.8/0.1/0.1 split. However, the actual file counts in the Hugging Face repositories vary significantly (e.g., MHD_64 has 11/10/10, active_matter has 45/16/21).
## Execution Time

Reading the data from clio-core took approximately 5 minutes.
