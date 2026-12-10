# The Well Wiki — Schema

This wiki documents the Well (Ohana, McCabe et al., NeurIPS 2024 Datasets and
Benchmarks, arXiv:2412.00568; data at https://huggingface.co/polymathic-ai).
It covers three things:
- what the data shows against the paper;
- how the data is ingested into clio-core with CAE;
- how ALCF models analyse it through clio-agent.

The pattern is [../llm-wiki.md](../llm-wiki.md), as in
[jerk](https://github.com/hyoklee/jerk). The LLM maintains every file under
`wiki/`. Raw sources are never modified: the paper `../doc/well.pdf` and the
Hugging Face files, which are not stored in git.

## Directory layout

```
wiki/
  CLAUDE.md              ← this file (schema)
  index.md               ← catalog of all wiki pages
  log.md                 ← append-only event log, newest first
  overview.md            ← high-level synthesis
  source-*.md            ← one page per raw source (paper, HF listing, HDF5 layout, OMNI)
  concept-*.md           ← reusable concept / entity pages
```

Long reports live in `../doc/`, with a `YYYYMMDD_` prefix for dated runs.
Code lives in `../src/` and `../bench/`, and OMNI files in `../omni/`.
Bulk data, runtime state and agent workspaces live on
`/lus/flare/projects/IOWarp/hyoklee/well` (never `/home`: quota).

## Page conventions

- GitHub-flavored markdown. Prose cross-references use `[[page-name]]`;
  actual links use `[text](file.md)`.
- A source page lists: origin (URL or path), size, structure, key fields, and
  the clio-core tags it becomes.
- A concept page lists: definition, where it appears, numbers with their
  source, and related concepts.
- Every number is reproducible. Name the script and the JSON it came from:
  - `../src/ref/well_layout.py` → `../bench/well/results/layout.json`;
  - `../src/ref/well_verify.py` → `../bench/well/results/reference_verify.json`.
- When a claim contradicts the paper, say so on the page and in
  [concept-paper-vs-data.md](concept-paper-vs-data.md).

## Workflows

### Ingest a new source (another dataset, the train split, a new HF revision)
1. Extend `../omni/make_omni.py` (or add an OMNI file in `../omni/`).
2. Start the runtime with `../bench/well/clio_run.sh`.
3. Run `clio-cae` and check the manifest with `cte_read.manifest()`.
4. Re-run `well_inventory.py` → `well_headers.py` → `well_layout.py` if the
   HF listing changed.
5. Write `source-<name>.md`, update the affected `concept-*.md` pages and
   `index.md`, and append to `log.md`.

### Run a benchmark
1. Run `../bench/well/perf_access.sh` for data access, and `sweep.sh` /
   `run_agent_well.sh` for models.
2. Score with `score_agents.py --rerun` and `summarize.py`.
3. Write a dated `../doc/YYYYMMDD_*.md`, then update
   [concept-clio-core-performance.md](concept-clio-core-performance.md),
   [concept-alcf-models.md](concept-alcf-models.md) and `log.md`.
4. Agent runs lock `src/`, `doc/`, `wiki/` and every other copy of the data
   with `chmod 000`.

### Answer a query
1. Read `index.md`, then the pages it points to.
2. If the answer is new and durable, file it on a concept page and log it.

### Lint
- Orphan pages (no inbound link from `index.md` or another page).
- Numbers that disagree between pages and the results JSON.
- Fork branches noted here that have since been merged upstream.
