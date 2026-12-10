# Concept: time steps and grids

The paper (§3, App. C) says the data is "provided on uniform grids and sampled
at constant time intervals".

Two thresholds are used:
- a trajectory is **non-uniform** if max Δt / min Δt > 1.05;
- it has a **repeated stamp** if some Δt ≤ 0.

Checks: [../src/ref/well_verify.py](../src/ref/well_verify.py) for the test
split, and the header scan for every file.

| Dataset | Finding |
|---|---|
| viscoelastic_instability | `time` is per trajectory (`sample_varying`). **8 of 22 test trajectories repeat a stamp**, e.g. CAR traj 0 …2567, 2568, 2568, 2569; CAR traj 2 twice. The two frames under the same stamp differ by ~30% (normal step), so the label is wrong, not the frame duplicated. Trajectories are 20 or 60 steps (Table 1: "variable"). |
| helmholtz_staircase | Δt constant inside a file, but each file is one ω sampled over one period in 50 steps: Δt 0.051 (ω=2.51) to 2.04 (ω=0.063), ×40 across files (I-7, found by agents) |
| rayleigh_taylor_instability | Δt varies 0.264–0.442 (×1.67) inside every file: genuinely non-uniform |
| planetswe | Δt 0.984–1.018 (±2%); latitude spacing ±1% (θ is not uniform) |
| rayleigh_benard | Δt 0.248–0.252 (±1%) |
| convective_envelope_rsg | radial grid log-uniform (Δr ×22 inner→outer); Table 1 says (r,θ,φ) |
| post_neutron_star_merger | Δt ±0.01% (fp32 rounding only) |

All other datasets are uniform. No field in the 26.5 GB test split contains
NaN or Inf.
