# Source: the paper (arXiv:2412.00568v3)

- **Origin:** https://arxiv.org/abs/2412.00568 → [../doc/well.pdf](../doc/well.pdf)
  (v3, 20 Nov 2026). NeurIPS 2024 Datasets and Benchmarks.
- **Authors:** Ohana, McCabe et al. (Polymathic AI, Flatiron Institute, and
  domain experts).
- **Size:** 50+ pages. The checkable claims are in §3, Tables 1–4, §4.1 and
  Appendix E.

## Claims used as checks

| Where | Claim |
|---|---|
| Abstract, §3 | 15 TB, 16 datasets, 6.9 GB to 5.1 TB each |
| §3 | HDF5, uniform grids, constant time intervals, fp32, arrays `(n_traj, n_steps, coord…)` |
| §3 | random 0.8/0.1/0.1 train/valid/test split of `n_traj` |
| Table 1 | coordinate system, resolution, `n_steps`, `n_traj` per dataset |
| Table 4 | size (GB), run time, hardware per dataset |
| Table 2 | one-step test VRMSE of FNO, TFNO, U-net, CNextU-net |
| Table 3 | rollout test VRMSE over windows 6:12 and 13:30 |
| §4 | "CNextU-net outperforms the others on 8 of the 17"; "9/17 favor U-net type, 8 spectral" |
| §4.1, Fig. 6 | TRL2D: loss concentrated in the pressure field |
| App. B.3 | HDF5 specification: root attrs (`n_trajectories`, `grid_type`, …), `dimensions`, `boundary_conditions`, `t0/t1/t2_fields` |
| App. E.3 | VRMSE = sqrt(⟨|u−v|²⟩ / (⟨|u−ū|²⟩ + 1e-7)) |

The verdict for each claim is in
[concept-paper-vs-data.md](concept-paper-vs-data.md).
