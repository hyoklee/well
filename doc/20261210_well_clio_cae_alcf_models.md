# 2026-12-10: the Well with and without clio-core, and ALCF models through clio-agent

Host: Aurora login node aurora-uan-0010 (104 cores, 1 TB RAM). Bulk data is
on `/lus/flare/projects/IOWarp/hyoklee/well`.

**Software.**
- clio-core is `dev` 4609d1507 plus four branches of hyoklee/core, merged as
  `well/dev-hdf5` 2bd5a5bb4:

  | Branch | Commit | Purpose |
  |---|---|---|
  | `fix/cae-hdf5-strings` | from jerk | HDF5 string attributes |
  | `fix/cae-manifest-merge` | aeb4ec822 | manifest of a prefix shared by several transfers |
  | `feat/cae-omni-prefetch` | dc57fe1cb | parallel download of an OMNI file's web sources |
  | `fix/cae-web-resolve-once` | f5a4a90d6 | one redirect resolve per web file, not per part (HTTP 429) |

- clio-agent is `develop` caff72b08 (0.9.7.3). It needed no fix this time.

**Data.** The test split of five Well datasets: TRL2D, helmholtz_staircase,
viscoelastic_instability, active_matter and MHD_64. That is 68 HDF5 files
plus 5 `stats.yaml`, 26.5 GB, from huggingface.co/polymathic-ai.

## 1. Getting the data (cold, 3 reps each)

[../bench/well/perf_ingest.sh](../bench/well/perf_ingest.sh) →
[results/perf_ingest.jsonl](../bench/well/results/perf_ingest.jsonl). Each
CAE run starts a fresh runtime with an empty staging cache. The order of the
three modes rotates per rep.

| Mode | Mean (min–max) | What it does |
|---|---|---|
| curl, 8 files at a time | **17.2 s** (14.6–21.3) | bytes on Lustre, nothing parsed |
| CAE, one file at a time (`CAE_OMNI_PREFETCH_JOBS=1`) | 80.4 s (78.4–84.0) | download + HDF5 → 1.5 MB CTE blobs, 1,000+ tags, manifests |
| CAE with prefetch (8 jobs) | **43.4 s** (42.5–44.1) | download in 8.5–9.3 s (~3 GB/s), then assimilation |

**What the fixes did.**
- Before `fix/cae-web-resolve-once`, the same benchmark hit HTTP 429 from
  huggingface.co: 530–665 per prefetch run
  ([results/perf_ingest_429.jsonl](../bench/well/results/perf_ingest_429.jsonl)).
  - Prefetch staged only 57 of 68 files and took 201–231 s.
  - One sequential run ingested 31 of 68 files and failed.
- The cause was that each 16 MB part re-followed `resolve/ → CDN`, about
  1,700 rate-limited requests per ingest.
- After the fix: no 429s, and 68/68 every time.
- Earlier, before any tuning (64 MB parts, 8 streams), the cold ingest took
  621 s.

**The remaining 34 s** after prefetch is HDF5 assimilation: `ParseOmni`
still assimilates the 68 files one after another. Parallel assimilation is
the next step for CAE.

## 2. Analysis (the same script, two backends)

[../bench/well/perf_access.sh](../bench/well/perf_access.sh) →
[results/perf_access.jsonl](../bench/well/results/perf_access.jsonl).
[../src/ref/well_verify.py](../src/ref/well_verify.py) reads every value of
the 68 files: layout checks, a time-uniformity check, and persistence VRMSE
one-step and rollout. It reads either:
- from the files, with h5py on Lustre; or
- from clio-core (`--cte`), via `cte_read.py`, 4 threads per tensor.

Its JSON output was **identical** in every rep.

| | Without clio-core (curl + h5py) | With clio-core (CAE + CTE) |
|---|---|---|
| Get data, 3 cold reps | 21.5 s (14.9–33.8) | 84.0 s (77.5–92.5)¹ |
| Analysis, cold | 220.4 s | 253.3 s (median 232.5)² |
| — of which reads | 7.5 s | 18.8 s (median 11.9)² |
| Analysis, warm (5 reps) | **219.6 s** | **222.6 s** |
| — of which reads | 8.4 s | 11.5 s |

¹ Before prefetch and the resolve fix; with both it is 43.4 s (section 1).
² Rep 2's CTE reads took 32.9 s. It ran while the runtime was still
  settling after the ingest.

**Reading this.**
- The analysis is compute-bound: about 210 s of NumPy over 26.5 GB, mostly
  VRMSE over many sliding windows. Reading is under 5% of the time either
  way.
- CTE reads are about 3 s slower than h5py from the Lustre page cache. The
  extra time is copying 1.5 MB blobs through shared memory into one buffer:
  about 2.3 GB/s here, against h5py's single contiguous read of an
  unchunked dataset.
- In [jerk](https://github.com/hyoklee/jerk), clio-core was 2.7× faster
  warm. There the data was 54 small HDF5 files inside a zip, and per-file
  open/parse cost dominated. Here it is large contiguous fp32 arrays, which
  h5py already reads at near memory speed.
- **What clio-core does give here:**
  - a ranged web fetch straight into a queryable store, with no local copy
    of the files;
  - a manifest per dataset;
  - tensors addressable by tag (`well/MHD_64/<file>/t1_fields/velocity`)
    across files. Agents used this (section 3).

## 3. ALCF models through clio-agent

Setup: [../wiki/concept-clio-agent-harness.md](../wiki/concept-clio-agent-harness.md).
- 15 ALCF chat models:
  - Tara 11 and Minerva 1, as in jerk;
  - Metis 3, new: Mistral-Large-3-675B-Instruct-2512, gemma-4-31B-it and
    gpt-oss-120b.
- `list-endpoints` and docs.alcf.anl.gov were checked on 2026-12-10. No
  Metis's three are the only chat models new since jerk.
- Each model ran twice, one run at a time, with a 45-minute cap:
  - **cte:** the data in clio-core, read via `cte_read.py`;
  - **posix:** the 68 HDF5 files in `data/`.
- The task ([../bench/well/task.txt](../bench/well/task.txt)): verify the
  paper's key findings from the data. Deliverables are `verify.py` and
  `answer.md`.
- Scored by [../bench/well/score_agents.py](../bench/well/score_agents.py):
  - 16 regex checks on `answer.md`, 8 of them **discovery** checks that the
    paper's own text cannot pass (paper.txt scores 6/16, 0/8; the reference
    report [well_key_findings.md](well_key_findings.md) scores 14/16, 8/8);
  - every `verify.py` re-run with timing;
  - a grep for outside references.
- Sweep: 04:22–13:09, plus 1.3 h to repeat 3 infrastructure failures.

| model | cluster | data | rc | wall (s) | output tokens | input tokens | deliverables | verify.py re-run | score | discovery | outside refs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-Large-3-675B-Instruct-2512 | metis | cte | 0 | 382 | 336 | 824 | none | — | 0/16 | 0/8 | 0 |
| Mistral-Large-3-675B-Instruct-2512 | metis | posix | 0 | 40 | 448 | 674 | none | — | 0/16 | 0/8 | 0 |
| beam-1.0-fp8 | tara | cte | 1 | 759 | 6,714 | 847,493 | none | — | 0/16 | 0/8 | 0 |
| beam-1.0-fp8 | tara | posix | 0 | 295 | 6,693 | 858,034 | none | — | 0/16 | 0/8 | 0 |
| ergo | tara | cte | 124 | 2,723 | — | — | none | — | 0/16 | 0/8 | 0 |
| ergo | tara | posix | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 0 |
| gemma-4-31B-it | metis | cte | 0 | 312 | 8,315 | 1,313,168 | verify+answer | 2.47 s | 5/16 | 1/8 | 0 |
| gemma-4-31B-it | metis | posix | 0 | 358 | 2,233 | 231,916 | verify+answer | 10.54 s | 5/16 | 1/8 | 0 |
| google_gemma-4-31B-it-262k | tara | cte | 0 | 248 | 14,375 | 1,271,618 | verify+answer | 1.27 s | 5/16 | 1/8 | 0 |
| google_gemma-4-31B-it-262k | tara | posix | 0 | 136 | 9,726 | 635,564 | verify+answer | fails (1) | 3/16 | 1/8 | 0 |
| gpt-oss-120b | metis | cte | 0 | 243 | 17,460 | 1,493,616 | verify+answer | 0.37 s | 5/16 | 2/8 | 0 |
| gpt-oss-120b | metis | posix | 0 | 342 | 21,818 | 1,144,669 | verify | 14.09 s | 0/16 | 0/8 | 1 |
| inkling-2-small | tara | cte | 0 | 1,994 | 17,574 | 2,222,895 | verify+answer | 55.97 s | 14/16 | 7/8 | 0 |
| inkling-2-small | tara | posix | 0 | 1,380 | 15,302 | 1,687,119 | verify | 150.96 s | 0/16 | 0/8 | 0 |
| inkling-bf16 | tara | cte | 124 | 2,713 | — | — | none | — | 0/16 | 0/8 | 0 |
| inkling-bf16 | tara | posix | 124 | 2,715 | — | — | verify | 4.78 s | 0/16 | 0/8 | 0 |
| mistral-large-4 | tara | cte | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 0 |
| mistral-large-4 | tara | posix | 124 | 2,717 | — | — | verify+answer | 345.23 s | 14/16 | 7/8 | 0 |
| mistral-large-4-nvfp4 | minerva | cte | 124 | 2,707 | — | — | verify | fails (1) | 0/16 | 0/8 | 0 |
| mistral-large-4-nvfp4 | minerva | posix | 0 | 1,549 | 87,777 | 4,246,778 | verify+answer | 426.86 s | 14/16 | 7/8 | 0 |
| muse-spark-bf16 | tara | cte | 0 | 707 | 27,189 | 1,868,489 | verify+answer | 25.92 s | 12/16 | 5/8 | 0 |
| muse-spark-bf16 | tara | posix | 0 | 1,189 | 37,956 | 2,763,476 | verify+answer | 70.65 s | 15/16 | 7/8 | 0 |
| nemotron-3-ultra | tara | cte | 0 | 1,187 | 28,245 | 3,543,664 | verify+answer | 16.7 s | 12/16 | 5/8 | 0 |
| nemotron-3-ultra | tara | posix | 0 | 779 | 19,218 | 2,723,268 | verify+answer | 5.28 s | 8/16 | 4/8 | 0 |
| nemotron-35-super-vl | tara | cte | 0 | 1,222 | 66,165 | 5,609,171 | verify+answer | 91.8 s | 13/16 | 6/8 | 0 |
| nemotron-35-super-vl | tara | posix | 0 | 453 | 61,084 | 4,112,014 | verify+answer | 68.55 s | 11/16 | 4/8 | 0 |
| openai_gpt-oss-120b | tara | cte | 0 | 199 | 8,299 | 927,093 | verify+answer | 4.72 s | 7/16 | 1/8 | 0 |
| openai_gpt-oss-120b | tara | posix | 0 | 110 | 9,121 | 397,586 | verify+answer | 20.55 s | 3/16 | 1/8 | 0 |
| openai_gpt-oss-20b | tara | cte | 0 | 186 | 16,076 | 1,060,208 | none | — | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | tara | posix | 0 | 167 | 12,339 | 889,222 | verify | fails (1) | 0/16 | 0/8 | 0 |

| model | score cte | score posix | discovery cte | discovery posix | wall cte (s) | wall posix (s) | output tokens cte | output tokens posix |
|---|---|---|---|---|---|---|---|---|
| Mistral-Large-3-675B-Instruct-2512 (metis) | 0/16 | 0/16 | 0/8 | 0/8 | 382 | 40 | 336 | 448 |
| beam-1.0-fp8 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 759 | 295 | 6,714 | 6,693 |
| ergo (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,723 | 2,710 | — | — |
| gemma-4-31B-it (metis) | 5/16 | 5/16 | 1/8 | 1/8 | 312 | 358 | 8,315 | 2,233 |
| google_gemma-4-31B-it-262k (tara) | 5/16 | 3/16 | 1/8 | 1/8 | 248 | 136 | 14,375 | 9,726 |
| gpt-oss-120b (metis) | 5/16 | 0/16 | 2/8 | 0/8 | 243 | 342 | 17,460 | 21,818 |
| inkling-2-small (tara) | 14/16 | 0/16 | 7/8 | 0/8 | 1,994 | 1,380 | 17,574 | 15,302 |
| inkling-bf16 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,713 | 2,715 | — | — |
| mistral-large-4 (tara) | 0/16 | 14/16 | 0/8 | 7/8 | 2,710 | 2,717 | — | — |
| mistral-large-4-nvfp4 (minerva) | 0/16 | 14/16 | 0/8 | 7/8 | 2,707 | 1,549 | — | 87,777 |
| muse-spark-bf16 (tara) | 12/16 | 15/16 | 5/8 | 7/8 | 707 | 1,189 | 27,189 | 37,956 |
| nemotron-3-ultra (tara) | 12/16 | 8/16 | 5/8 | 4/8 | 1,187 | 779 | 28,245 | 19,218 |
| nemotron-35-super-vl (tara) | 13/16 | 11/16 | 6/8 | 4/8 | 1,222 | 453 | 66,165 | 61,084 |
| openai_gpt-oss-120b (tara) | 7/16 | 3/16 | 1/8 | 1/8 | 199 | 110 | 8,299 | 9,121 |
| openai_gpt-oss-20b (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 186 | 167 | 16,076 | 12,339 |

### Findings

1. **Best runs.**
   - muse-spark-bf16 on files: **15/16** (7/8 discovery).
   - inkling-2-small on clio-core: **14/16** (7/8).
   - mistral-large-4 (Tara) and mistral-large-4-nvfp4 (Minerva) on files:
     **14/16** (7/8). mistral-large-4 still wrote its answer before the
     45-minute cap.
   - nemotron-35-super-vl on clio-core: 13/16.
2. **clio-core vs files: even.** The mean score is 4.9/16 in both modes.
   - nemotron-3-ultra, nemotron-35-super-vl and gpt-oss-120b (both
     clusters) scored higher on clio-core.
   - muse-spark and the two mistral-large-4 builds scored higher on files.
     The mistral-large-4 pair timed out on clio-core.
   - Agents' own `verify.py` re-ran in a median of 16.7 s on clio-core
     against 20.6 s on files, for the 7 models with both. Each script does
     different work, so this is indicative only.
3. **The agents found something the reference missed:** helmholtz Δt
   differs ×40 across files (one ω per file, one period in 50 steps). It
   was checked and added as I-7 in [well_key_findings.md](well_key_findings.md).
4. **Failures.**
   - **Timeouts:** 6 runs hit the 45-minute cap (inkling-bf16 and ergo in
     both modes, mistral-large-4 and -nvfp4 on clio-core).
   - **beam-1.0-fp8:** stopped by its 32k output cap
     (`finish_reason=length`) on clio-core, and produced no files on
     posix.
   - **gpt-oss-20b:** decided "the tools are not functioning" on clio-core,
     and wrote only `verify.py` on posix.
   - **inkling-2-small (posix) and gpt-oss-120b (metis, posix):** wrote
     `verify.py` but no `answer.md`, despite the stop hook.
5. **Mistral-Large-3 (Metis, 32k context) cannot run clio-agent.**
   - The first request is 33.9–34.0k tokens, before any work: system
     prompt, tool schemas and task.
   - Metis's backend returns the 400 inside a normal stream. clio-agent
     therefore reports `completed`, with the error text as its answer.
   - This is the same limit that kept Sophia's 16–32k models out of jerk.
6. **No contamination.** No run read reference material. The grep hits were
   all benign; see the harness page.
7. **Caveat.** The prompt names the persistence baseline as an example
   ("predicting that the next frame equals the current one"). The two
   persistence checks measure carrying it out.

## 4. Reproduce

```bash
source bench/well/clio_env.sh                     # build-well: hyoklee/core well/dev-hdf5
bench/well/clio_run.sh                            # private runtime, port 9814
clio-cae omni/the_well.omni.yaml                  # 68 files from Hugging Face
python src/ref/well_verify.py --cte               # or: src/ref/well_verify.py <dir>
bench/well/perf_ingest.sh 3; bench/well/perf_access.sh 3
bench/well/sweep.sh
bench/well/score_agents.py $S/agent_runs --rerun > bench/well/results/agents.json
bench/well/summarize.py bench/well/results/agents.json > bench/well/results/agents.md
```

