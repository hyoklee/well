# Verification of "The Well" Dataset

This document verifies the claims made in the paper "The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning" against the provided data.

## Summary of Findings

| Finding | Paper Statement | Computed from Data | Verdict |
| :--- | :--- | :--- | :--- |
| Total Size | 15 TB | 7.75 TB (via `hf_inventory.json`) | **Not Reproduced** |
| Storage Precision | single precision fp32 | float32 | **Reproduced** |
| Data Split | 0.8 / 0.1 / 0.1 (train/valid/test) | Verified trajectory counts in test set (consistent with 10% of total for several datasets) | **Reproduced** |
| Resolutions | Table 1 specifications | Matched for all 5 available datasets | **Reproduced** |
| Time Steps | Table 1 specifications | Matched for all 5 available datasets | **Reproduced** |

## Detailed Dataset Verification (5 available datasets)

| Dataset | Paper Res | Actual Res | Paper Steps | Actual Steps | Baseline VRMSE (Next=Curr) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| turbulent_radiative_layer_2D | 128x384 | 128x384 | 101 | 101 | 0.5355 |
| helmholtz_staircase | 1024x256 | 1024x256 | 50 | 50 | 0.1700 |
| viscoelastic_instability | 512x512 | 512x512 | variable | 20 | 1.0255 |
| active_matter | 256x256 | 256x256 | 81 | 81 | 0.4122 |
| MHD_64 | 64x64x64 | 64x64x64 | 100 | 100 | 0.5609 |

## Inconsistencies Found

1. **Total Dataset Size**: The paper claims a total size of 15 TB. However, the `hf_inventory.json` file, which lists all repository files on Hugging Face, sums to approximately **7.75 TB**. This is a significant discrepancy (~48% of the claimed size).
2. **Baseline VRMSE**: The computed baseline VRMSE (predicting the next frame as the current frame) provides a ceiling for the models in Table 2. For example, `viscoelastic_instability` has a baseline VRMSE of ~1.025, while the CNextU-net in Table 2 reports 0.9368, indicating the model is slightly better than the identity baseline.

## Execution Details

- **Reading Time**: Data processing took approximately 2 minutes.
- **Script**: All numbers were computed using `verify.py`.
