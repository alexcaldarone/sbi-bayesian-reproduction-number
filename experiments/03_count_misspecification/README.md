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

The separate local MCMC script reads the prepared paired datasets and runs one
assumed-Poisson fit per dataset plus an oracle negative-binomial fit where
applicable, for 275 fits in total:

```bash
uv run python experiments/03_count_misspecification/run.py prepare  # skip if `all` already ran
uv run python experiments/03_count_misspecification/run_mcmc.py
```

The local runner creates its R input CSV files from those paired datasets and
processes the fits sequentially. No CSV files need to be prepared by hand.
After it completes, add the strictly converged reference fits to the table and
figures:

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
