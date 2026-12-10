# Concept: ALCF models on the Well through clio-agent

**Endpoints, checked 2026-12-10.** Sources: the gateway's `list-endpoints`
and docs.alcf.anl.gov (models page updated 2026-12-09).
- **Tara:** the same 11 chat models as jerk.
- **Minerva:** mistral-large-4-nvfp4.
- **Metis:** 3 chat models new to this benchmark: Mistral-Large-3-675B-Instruct-2512
  (32k context), gemma-4-31B-it (262k) and gpt-oss-120b (131k).
- **Excluded:** Sophia's vLLM models have 16–32k windows, too small for
  clio-agent (see Mistral-Large-3 below).

**Runs.** [../bench/well/sweep.sh](../bench/well/sweep.sh) ran 15 models ×
{cte, posix} = 30 runs, one at a time, each capped at 45 minutes.
- **cte:** the data in clio-core, read with `cte_read.py`.
- **posix:** the HDF5 files in `data/`.
- Scored by [../bench/well/score_agents.py](../bench/well/score_agents.py):
  16 checks, of which 8 are discovery checks that the paper's own text
  cannot pass (paper.txt: 6/16, 0/8; the reference report: 14/16, 8/8).
- Tables: [../bench/well/results/agents.md](../bench/well/results/agents.md).

| Model (cluster) | Score cte | Score posix | Discovery cte | Discovery posix |
|---|---|---|---|---|
| muse-spark-bf16 (tara) | 12/16 | **15/16** | 5/8 | **7/8** |
| inkling-2-small (tara) | **14/16** | 0 (no answer.md) | **7/8** | 0 |
| mistral-large-4 (tara) | timeout | 14/16 (timeout, answer written) | 0 | 7/8 |
| mistral-large-4-nvfp4 (minerva) | timeout | 14/16 | 0 | 7/8 |
| nemotron-35-super-vl (tara) | 13/16 | 11/16 | 6/8 | 4/8 |
| nemotron-3-ultra (tara) | 12/16 | 8/16 | 5/8 | 4/8 |
| gpt-oss-120b (tara) | 7/16 | 3/16 | 1/8 | 1/8 |
| gemma-4-31B-it (metis) | 5/16 | 5/16 | 1/8 | 1/8 |
| gemma-4-31B-it-262k (tara) | 5/16 | 3/16 | 1/8 | 1/8 |
| gpt-oss-120b (metis) | 5/16 | 0 (no answer.md) | 2/8 | 0 |
| inkling-bf16, ergo (tara) | timeout | timeout | 0 | 0 |
| beam-1.0-fp8 (tara) | output cap hit | no deliverables | 0 | 0 |
| gpt-oss-20b (tara) | "tools not functioning" | no answer.md | 0 | 0 |
| Mistral-Large-3 (metis) | prompt > 32k | prompt > 32k | 0 | 0 |

**Observations.**
- **Modes are even overall.** The mean score is 4.9/16 in both modes. The
  winner differs per model: nemotron and gpt-oss do better on clio-core,
  muse-spark and the mistral-large-4 pair better on files.
- **Speed.** Agents' `verify.py` re-run in a median of 16.7 s on clio-core
  against 20.6 s on the files (7 models with both re-running). The scripts
  do different amounts of work, so this is indicative only.
- **Missed by nearly everyone:**
  - the persistence *rollout* beating Table 3 is found by the top runs only;
  - the 7.75 "TB" total is often binary units mislabelled.
- **Found by agents but not by the reference:** helmholtz Δt changes ×40
  across files (I-7), now in [../doc/well_key_findings.md](../doc/well_key_findings.md).
- **Failures of the setup, not the model:**
  - **Mistral-Large-3 (32k):** clio-agent's system prompt and tool schemas
    alone are about 34k tokens. Metis's backend returns the 400 as assistant
    text, so the run "completes" with an error as its answer.
  - **First pass:** an expired token (401) and two dropped streams. Those
    three runs were repeated; the originals are in `old_agent_runs/`.
- **No contamination.** No run read reference material. Every
  outside-reference hit was benign and is explained in
  [concept-clio-agent-harness.md](concept-clio-agent-harness.md).

**Caveat.** The prompt suggests the persistence baseline ("predicting that
the next frame equals the current one"). The two persistence checks
therefore measure carrying out that experiment, not thinking of it.
