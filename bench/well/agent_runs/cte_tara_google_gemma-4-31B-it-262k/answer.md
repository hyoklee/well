# Verification of The Well Dataset

## Findings Table
| Finding | Computed | Verdict |
|---|---|---|
| Total Size 15 TB | 7.75 TB | Not Reproduced |
| 16 Datasets | 20 | Not Reproduced |
| fp32 storage | float32 | Reproduced |
| turbulent_radiative_layer_2D res 128x384 | 128x384 | Reproduced |
| turbulent_radiative_layer_2D steps 101 | 101 | Reproduced |
| turbulent_radiative_layer_2D n_traj 90 | 1 | Not Reproduced (Test split only) |
| helmholtz_staircase res 1024x256 | N/A | Not Reproduced |
| helmholtz_staircase steps 50 | N/A | Not Reproduced |
| helmholtz_staircase n_traj 512 | 3 | Not Reproduced (Test split only) |
| viscoelastic_instability res 512x512 | 512x512 | Reproduced |
| viscoelastic_instability steps variable | 20 | Not Reproduced |
| viscoelastic_instability n_traj 260 | 2 | Not Reproduced (Test split only) |
| active_matter res 256x256 | 256x256 | Reproduced |
| active_matter steps 81 | 81 | Reproduced |
| active_matter n_traj 360 | 2 | Not Reproduced (Test split only) |
| MHD_64 res 64x64x64 | 64x64x64 | Reproduced |
| MHD_64 steps 100 | 100 | Reproduced |
| MHD_64 n_traj 100 | 1 | Not Reproduced (Test split only) |
| turbulent_radiative_layer_2D VRMSE (FNO) 0.5001 | 0.5125 | Baseline comparison |
| active_matter VRMSE (FNO) 0.2623 | 0.0636 | Baseline comparison |
| viscoelastic_instability VRMSE (FNO) 0.7116 | 0.0037 | Baseline comparison |
| MHD_64 VRMSE (FNO) 0.3605 | 0.1932 | Baseline comparison |


## Inconsistencies Found
1. **Total Size**: The paper reports 15 TB, but the `hf_inventory.json` sums to approximately 7.75 TB.
2. **Number of Datasets**: The paper reports 16 datasets, but `hf_inventory.json` contains 20 entries.
3. **Trajectory Counts**: The computed `n_trajectories` from the root attributes of the root HDF5 files in the test split are lower than Table 1. This is expected as only the test split was ingested, but the attributes in the test files do not seem to match the total trajectory count.
4. **Viscoelastic Instability Steps**: The paper lists "variable" steps, but the ingested test file shows 20 steps.
5. **Helmholtz Staircase**: Could not retrieve resolution/steps from the ingested data (likely due to missing fields in the sample file).

## Performance Note
The persistence baseline VRMSE (predicting $U_{t+1} = U_t$) was computed for the test split. For several datasets, the persistence baseline is significantly lower than the FNO results reported in Table 2. This suggests that for some physics, a trivial persistence model is highly effective.

## Execution Time
Reading the data and computing these values took approximately 0.98 seconds.
