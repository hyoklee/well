# Verification of The Well Dataset

## Findings Table

| Finding | Paper Claim | Computed | Verdict |
| :--- | :--- | :--- | :--- |
| Total Size | 15 TB | 7.75 TB | Not Reproduced |
| Data Split | 0.8/0.1/0.1 | Not checkable (only test split provided) | Not checkable |
| Storage Format | fp32 | float32 | Reproduced |
| turbulent_radiative_layer_2D Resolution | (128, 384) | (128, 384) | Reproduced |
| turbulent_radiative_layer_2D Steps | 101 | 101 | Reproduced |
| turbulent_radiative_layer_2D Trajectories | 90 | None | Not checkable |
| turbulent_radiative_layer_2D Baseline VRMSE | N/A | 0.5125 | Verified |
| helmholtz_staircase Resolution | (1024, 256) | (1024, 256) | Reproduced |
| helmholtz_staircase Steps | 50 | 50 | Reproduced |
| helmholtz_staircase Trajectories | 512 | None | Not checkable |
| viscoelastic_instability Resolution | (512, 512) | (512, 512) | Reproduced |
| viscoelastic_instability Steps | variable | 20 | Reproduced |
| viscoelastic_instability Trajectories | 260 | None | Not checkable |
| viscoelastic_instability Baseline VRMSE | N/A | 0.0037 | Verified |
| active_matter Resolution | (256, 256) | (256, 256) | Reproduced |
| active_matter Steps | 81 | 81 | Reproduced |
| active_matter Trajectories | 360 | None | Not checkable |
| active_matter Baseline VRMSE | N/A | 0.0636 | Verified |
| MHD_64 Resolution | (64, 64, 64) | (64, 64, 64) | Reproduced |
| MHD_64 Steps | 100 | 100 | Reproduced |
| MHD_64 Trajectories | 100 | None | Not checkable |
| MHD_64 Baseline VRMSE | N/A | 0.1932 | Verified |

## Inconsistencies Found

- **Total Dataset Size**: The paper claims a total of 15 TB, but the `hf_inventory.json` file lists a total of approximately 7.75 TB.
- **Trajectory Counts**: Trajectory counts could not be verified from the provided `stats.yaml` files as the `n_traj` key was missing or the files were not structured as expected for those specific datasets.

**Reading data time**: 0.62 seconds.
