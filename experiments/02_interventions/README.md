# 02 — Intervention settings

This is an out-of-distribution test, so it must not retrain. It loads
`../01_paired_recovery/outputs/checkpoints/{bayesflow_cnn_lstm.pkl,cfm.pt}`,
simulates O1--O8 from the explicit intervention definitions, and evaluates both
frozen posteriors on every setting.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/02_interventions/run.py all
```

Use `--smoke` on both commands for the tiny end-to-end workflow. Stages:
`prepare`, `evaluate`, `summarize`, `render`, `all`.

The separate local MCMC script reads the prepared `outputs/datasets/O4.npz` and
runs the matched reference for its first case:

```bash
uv run python experiments/02_interventions/run.py prepare  # skip if `all` already ran
uv run python experiments/02_interventions/run_mcmc.py
```

`run_mcmc.py` creates the R detection and prior-mean CSV files automatically;
no MCMC input files need to be prepared by hand.

After the local MCMC run completes, add its metrics and posterior band to the
outputs:

```bash
uv run python experiments/02_interventions/run.py summarize
uv run python experiments/02_interventions/run.py render
```

`plot.py` reproduces the paper's three-panel O4 figure: deterministic
intervention mean, reproduction number, and infections, with BayesFlow and CFM
overlaid on the same simulated trajectory. Before the separate MCMC run, the
figure contains only the neural methods; after the commands above, it also
contains the green MCMC reference. See the
[complete local MCMC workflow](../README.md#local-mcmc) for R setup, resuming,
output validation, and the cluster-to-local handoff.
