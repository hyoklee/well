# Overview: the Well, clio-core and ALCF models

**The data.** The Well (arXiv:2412.00568, NeurIPS 2024 D&B) is said to be
15 TB in 16 datasets of physics simulations, fp32 HDF5 on uniform grids.
Hugging Face holds 20 repositories with 8.52 TB.
- The headers of all 1,064 files were read remotely.
- Every value in the test splits of five datasets (68 files, 26.5 GB) was
  checked.
- Report: [../doc/well_key_findings.md](../doc/well_key_findings.md).

**What reproduces:** fp32 everywhere; every resolution; 11 Table 1 rows
exactly; Table 4 sizes per repository; no NaN or Inf; stats.yaml; and TRL2D's
pressure as the hardest field.

**What does not** ([concept-paper-vs-data.md](concept-paper-vs-data.md)):
- MHD_256 and periodic euler are not published. This accounts for the
  missing 7 TB.
- Table 1 counts for active_matter (225, not 360), acoustic, RT, MHD_64,
  visco and euler.
- The split is not 0.8/0.1/0.1 in 8 repositories.
- `n_trajectories` = −1550 in euler_openBC files.
- Repeated time stamps in 8 of 22 viscoelastic test trajectories; RT Δt
  ×1.67; helmholtz Δt ×40 across files.
- `old_and_problematic_data/` folders ship in the repositories.
- The paper's "8 of 17" claim does not match its own Table 2 (10 of 17).

**Not in the paper:** persistence (copy the last frame) beats every trained
model's rollout on active_matter and MHD_64, and U-net on viscoelastic
([concept-persistence-baseline.md](concept-persistence-baseline.md)).

**clio-core.** CAE ingests the 68 files straight from Hugging Face into CTE
tags ([source-omni.md](source-omni.md)).
- It needed four fork branches. Two fix real bugs: a corrupt shared-prefix
  manifest, and HTTP 429 from per-part redirects. One adds parallel
  prefetch ([concept-cae-web-hdf5-ingest.md](concept-cae-web-hdf5-ingest.md)).
- Ingest takes 43 s against curl's 17 s.
- The analysis runs at the same speed from clio-core and from the files
  (compute-bound, large contiguous arrays), with identical output
  ([concept-clio-core-performance.md](concept-clio-core-performance.md)).

**Models.** 15 ALCF models (11 Tara, 1 Minerva, 3 new on Metis) × {clio-core,
files} through clio-agent.
- Best: muse-spark-bf16 15/16 on files, inkling-2-small 14/16 on clio-core,
  and the mistral-large-4 pair 14/16 on files.
- The two modes score the same on average.
- See [concept-alcf-models.md](concept-alcf-models.md).
