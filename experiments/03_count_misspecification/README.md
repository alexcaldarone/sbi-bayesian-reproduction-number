# 03 — Count misspecification

The script generates common-latent Poisson and negative-binomial epidemics at
every gamma, then evaluates the Poisson-trained CNN--LSTM and CFM checkpoints
from Experiment 01 without retraining.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/03_count_misspecification/run.py all
```

Use `--smoke` on both commands for the tiny workflow. Stages: `prepare`,
`evaluate`, `summarize`, `render`, `all`.

`prepare` writes one assumed-Poisson row per dataset plus an oracle-negbin row
where applicable to `outputs/mcmc_manifest.csv`. The full manifest has 275 rows:

```bash
uv run python scripts/run_mcmc.py experiments/03_count_misspecification/outputs/mcmc_manifest.csv
```

The local runner processes those rows sequentially. After it completes, add the
strictly converged reference fits to the table and figures:

```bash
uv run python experiments/03_count_misspecification/run.py summarize
uv run python experiments/03_count_misspecification/run.py render
```

Incomplete or non-converged MCMC fits remain excluded from the summary.

After the assumed-Poisson MCMC rows have run, rerun `render` to include their
posterior bands in the paper's side-by-side reproduction-number and infection
figures. Without them the same layout is produced with the two neural methods.
See the [complete local MCMC workflow](../README.md#local-mcmc) for R setup,
resuming, output validation, and the cluster-to-local handoff.
