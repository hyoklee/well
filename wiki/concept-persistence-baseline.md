# Concept: the persistence baseline

**Definition.** Predict that the next frame equals the current one:
û(t+1) = u(t). No training. It is the natural floor for an autoregressive
surrogate. The paper reports only the mean predictor (VRMSE = 1).

**Computed** by [../src/ref/well_verify.py](../src/ref/well_verify.py) on the
test split. Results are in
[reference_verify.json](../bench/well/results/reference_verify.json).
- **One-step:** the sliding windows of Table 2 (4 frames of history, targets
  t = 4…T−1).
- **Rollout:** start from frame 3, hold it fixed, and average VRMSE over
  rollout steps 6–12 and 13–30 (Table 3's windows).

| Dataset | One-step | Table 2 best | Rollout 6:12 / 13:30 | Table 3 best |
|---|---|---|---|---|
| TRL2D | 0.576 | 0.196 (CNextU-net) | 1.17 / 1.58 | 0.54 / 1.01 |
| helmholtz_staircase | 0.154 | 0.00046 (FNO) | 1.25 / 2.18 | 0.002 / 0.003 |
| viscoelastic_instability | 1.033 | 0.700 (TFNO); U-net 4.30 | 1.01 / 1.00 | 0.52 |
| active_matter | 0.363 | 0.047 | **1.43 / 1.76** | 2.11 / 2.62 |
| MHD_64 | 0.418 | 0.163 | **1.17 / 1.34** | 1.24 / 1.61 |

**Findings.**
- Persistence beats **all four** models on both rollout windows for
  active_matter and MHD_64.
- viscoelastic U-net (4.30) is 4× worse than persistence.
- On TRL2D, FNO and TFNO are only slightly better than persistence at one
  step, and worse over 6:12.
- helmholtz (linear periodic waves) is where the trained models clearly win.

**Per field (one-step persistence):**
- TRL2D: pressure 1.13 ≫ velocity 0.45 > density 0.27, consistent with
  Figure 6.
- viscoelastic: pressure 1.43 and C 1.18 change faster than a frame.

Related: [concept-vrmse.md](concept-vrmse.md).
