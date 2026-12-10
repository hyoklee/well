# Source: the Well HDF5 files

- **Origin:** `data/{train,valid,test}/*.hdf5` in each HF repository; 1,064
  files. The headers of all of them were read remotely into
  [../bench/well/results/headers.jsonl](../bench/well/results/headers.jsonl).
- **Format:** paper App. B.3. Every field is float32 and stored contiguously
  (no chunking, no compression), which is why ranged reads work well.

## Layout (MHD_64/MHD_Ma_2_Ms_7.hdf5)

| Path | Shape / type | Notes |
|---|---|---|
| `/` attrs | — | `dataset_name`, `grid_type` (cartesian/spherical), `n_spatial_dims`, `n_trajectories`, `simulation_parameters` + one attr per parameter (`Ma`, `Ms`) |
| `/dimensions/time` | (T,) or (B, T) if `sample_varying` | float32 |
| `/dimensions/x,y,z` | (N,) | grid coordinates |
| `/boundary_conditions/<name>` | group + `mask` (bool) | `bc_type` PERIODIC / WALL / OPEN |
| `/scalars/<param>` | () | the simulation parameters again |
| `/t0_fields/density` | (B, T, 64, 64, 64) float32 | scalar fields; `time_varying` false fields drop the T axis |
| `/t1_fields/velocity`, `magnetic_field` | (B, T, 64, 64, 64, 3) | vectors |
| `/t2_fields/*` | (B, T, …, D, D) | tensors (active_matter D, E; viscoelastic C) |

## The five datasets read in full (test split)

| Dataset | Files | Trajectories | Steps | Grid | Fields |
|---|---|---|---|---|---|
| turbulent_radiative_layer_2D | 9 | 9 | 101 | 128×384 | density, pressure, velocity |
| helmholtz_staircase | 16 | 48 | 50 | 1024×256 | pressure_re, pressure_im (+ static mask) |
| viscoelastic_instability | 7 | 22 | 20 or 60 | 512×512 | c_zz, pressure, velocity, C |
| active_matter | 21 | 26 | 81 | 256×256 | concentration, velocity, D, E |
| MHD_64 | 10 | 10 | 100 | 64³ | density, velocity, magnetic_field |

## In clio-core

These files become tags
`well/<dataset>/<file>.hdf5/<group>/<name>` (blobs `chunk_N` of 1.5 MB,
`description` = `tensor<float32, …>`, `attributes`), with root attributes on
`well/<dataset>/<file>.hdf5`. See [source-omni.md](source-omni.md).

Quirks: [concept-time-and-grids.md](concept-time-and-grids.md),
[concept-table1-layout.md](concept-table1-layout.md).
