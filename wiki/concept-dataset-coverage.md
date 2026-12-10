# Concept: what of the Well is actually published

Source: [../bench/well/results/layout.json](../bench/well/results/layout.json)
(from [../src/ref/well_layout.py](../src/ref/well_layout.py)).

- **Paper:** 15 TB, 16 datasets. Table 4 lists 21 rows (variants split) that
  add up to **15.5 TB**.
- **Hugging Face (2026-12-10):** 20 repositories, **8.52 TB** (7.75 TiB).
- **Missing:**
  - **MHD_256** (Table 4: 4,580 GB): no repository.
  - **euler_multi_quadrants with periodic b.c.**, the variant benchmarked in
    Table 2 ("euler_multi_quadrants (periodic b.c.)"). Only
    `euler_multi_quadrants_openBC` is published: 2,648 GB and 5,000
    trajectories, against Table 4's 5,170 GB and Table 1's 10,000. Table 4's
    5,170 GB apparently counts both boundary conditions.
- **Per-repository sizes** are 0.9–1.15× Table 4. Table 4 looks like GiB in
  places. shear_flow (471 GB against 547) is the only repository clearly
  smaller.
- **`old_and_problematic_data/`** ships inside the main repositories:
  - MHD_64: 1 file, 5.9 GB, 8 trajectories;
  - acoustic_scattering_inclusions: 2 files, 16.2 GB.

  The paper does not mention them. They are excluded from every count here.

Related: [concept-table1-layout.md](concept-table1-layout.md),
[source-hf-inventory.md](source-hf-inventory.md).
