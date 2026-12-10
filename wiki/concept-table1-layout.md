# Concept: Table 1 layout, the split, and n_trajectories

Source: the shapes of every HDF5 file, read remotely
([../src/ref/well_headers.py](../src/ref/well_headers.py) →
[headers.jsonl](../bench/well/results/headers.jsonl) →
[layout.json](../bench/well/results/layout.json)). Trajectories are counted
from the first time-varying field's leading axis, not from the attribute.

## Matches Table 1 exactly
convective_envelope_rsg (29, 100), gray_scott (1200, 1001), helmholtz (512,
50), planetswe (120, 1008), post_neutron_star_merger (8, 181), rayleigh_benard
(1750, 200), shear_flow (1120, 200), supernova 64 + 128 (740 + 260 = 1000,
59), turbulence_gravity_cooling (2700, 50), TRL2D and TRL3D (90, 101).
Resolutions match for all datasets.

## Does not match
| Dataset | Table 1 | Files |
|---|---|---|
| active_matter | 360 traj | 225 (175/24/26) |
| acoustic_scattering | 8000 traj, 100 steps | 7,598; 102 steps (discontinuous, inclusions), 202 (maze) |
| rayleigh_taylor_instability | 45 traj, 120 steps | 65 (45/10/10), 119 |
| MHD_64 | 100 | 97 (85+old file excluded) |
| viscoelastic_instability | 260 | 257 |
| euler_multi_quadrants | 10000, 100 steps | 5,000 (openBC only), 101 |

## 0.8/0.1/0.1
Exact in 12 of 20 repositories. The test fraction is otherwise:
- active_matter **0.116**;
- rayleigh_taylor 0.154 (train is 45, Table 1's total);
- post_neutron_star_merger 0.125 (1 of 8);
- acoustic_inclusions 0.111;
- MHD_64 0.103;
- convective_envelope_rsg 0.103;
- helmholtz 0.094;
- viscoelastic 0.086.

## The n_trajectories attribute
110 of 140 `euler_multi_quadrants_openBC` files carry a root `n_trajectories`
that disagrees with the fields; one value is **−1550** while the fields hold
10. All other repositories are consistent. A loader that trusts the attribute
(App. B.3 says it is "B", the batch dimension) misreads these files.
