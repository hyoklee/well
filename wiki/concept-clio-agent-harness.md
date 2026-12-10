# Concept: the clio-agent harness for the Well

[../bench/well/run_agent_well.sh](../bench/well/run_agent_well.sh), adapted
from jerk.
- **Agent:** clio-agent `develop` caff72b08, run unattended
  (`clio-agent -q --json --workspace`), with one agent home per run on
  `/lus/flare`.
- **Provider:** `argonne_metis`, with `CLIO_LM_API_BASE` set to the cluster's
  gateway URL.
- **Context and output caps** come from the ALCF model table:
  - gpt-oss-20b 64k;
  - gpt-oss-120b 128k;
  - gemma 256k;
  - Mistral-Large-3 32k (output 8k);
  - all others 1M (output 32k).
- **Workspace:**
  - `paper.txt` (pdftotext of the paper);
  - `hf_inventory.json`;
  - `prompt.txt` ([prompt_cte.txt](../bench/well/prompt_cte.txt) or
    [prompt_posix.txt](../bench/well/prompt_posix.txt));
  - cte mode: `cte_read.py`, `clio_env.sh` and `omni.yaml`;
  - posix mode: `data/` hard-linked from the reference copy.
- **Preflight (cte):** the runtime must still list 68 manifest rows.
- **Stop hook:** `deliverables_stop_hook.py` makes the agent continue until
  `verify.py` and `answer.md` exist (at most 3 times).
- **Locks:** while an agent runs, everything that holds answers or another
  copy of the data is `chmod 000` and restored on exit: `src/`, `doc/`,
  `wiki/`, `results/`, the scratch reference copies, `perf*`, `dvcache`,
  other runs' workspaces and homes, and jerk.

**Outside-reference grep** (score_agents.py), over each workspace and agent
home. It looks for the reference scripts, the result files, other runs'
directories and `.claude`. What it found in this sweep, all benign:
- the `omni.yaml` header comment that names `well_inventory.py` and
  `well_headers.py`, now ignored;
- `ls` of the build's `bin/`, which lists `cae_dataverse_*` test programs;
  the pattern now requires `.clio/cae_dataverse`;
- gpt-oss-120b (metis) globbing a mistyped path to its own workspace.

**Lessons.**
- The lock list must not include the sweep's own log. A `chmod 000` on
  `sweep.log` hid the progress, so it is now excluded.
- Bash reads a running script as it executes. Edit `run_agent_well.sh`
  during a sweep only by writing a copy and `mv`-ing it into place.
- Sweep wall time: about 9 h for 30 runs, plus 1.3 h of reruns.
