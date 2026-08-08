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

`prepare` also writes `outputs/mcmc_manifest.csv` for the matched O4 reference:

```bash
Rscript scripts/run_mcmc_reference.R \
  --manifest experiments/02_interventions/outputs/mcmc_manifest.csv --task-id 0
```

`plot.py` reproduces the paper's three-panel O4 figure: deterministic
intervention mean, reproduction number, and infections, with BayesFlow and CFM
overlaid on the same simulated trajectory.
