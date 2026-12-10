# Concept: paper vs data (running list)

The full report is [../doc/well_key_findings.md](../doc/well_key_findings.md).
Each ID below is a finding there.

| ID | Paper | Data | Page |
|---|---|---|---|
| I-1 | 15 TB, 16 datasets | 8.52 TB on HF; MHD_256 and periodic euler missing | [concept-dataset-coverage.md](concept-dataset-coverage.md) |
| I-2 | Table 1 counts | active_matter 225 (not 360), acoustic 7,598 and 102/202 steps, RT 65 and 119 steps, MHD_64 97, visco 257, euler 5,000 | [concept-table1-layout.md](concept-table1-layout.md) |
| I-3 | 0.8/0.1/0.1 split | not in 8 of 20 repos, e.g. active_matter test 26 = 0.116 | [concept-table1-layout.md](concept-table1-layout.md) |
| I-4 | `n_trajectories` attr = B | wrong in 110 of 140 euler_openBC files (e.g. −1550) | [concept-table1-layout.md](concept-table1-layout.md) |
| I-5 | constant time intervals, uniform grids | visco repeated time stamps in 8 of 22 test trajectories; RT Δt ×1.67; RSG log-r grid | [concept-time-and-grids.md](concept-time-and-grids.md) |
| I-7 | constant time intervals | helmholtz Δt ×40 across files (one period per ω); found by 5 agent runs | [concept-time-and-grids.md](concept-time-and-grids.md) |
| I-6 | — | `old_and_problematic_data/` shipped in MHD_64 and acoustic_inclusions | [concept-dataset-coverage.md](concept-dataset-coverage.md) |
| P-1..4 | Tables 2–3 (no trivial baseline) | persistence beats every model on rollouts for active_matter and MHD_64; beats U-net on visco one-step | [concept-persistence-baseline.md](concept-persistence-baseline.md) |
| T-1 | "CNextU-net best on 8 of 17", "9 U-net vs 8 spectral" | Table 2 as printed: 10 of 17, 11 vs 6 | [concept-vrmse.md](concept-vrmse.md) |

Reproduced: fp32 everywhere, resolutions, 11 Table 1 rows exactly, Table 4
sizes per repo, TRL2D pressure as the hardest field, stats.yaml, and no
NaN/Inf.
