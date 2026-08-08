# 04 — Fixed-period Swiss application

`prepare` loads and smooths the declared Swiss dates from `data/raw/`.
`evaluate` draws from the three Experiment 01 posteriors. The neural networks are
not fitted to Swiss observations. The neural `all` stage does not run MCMC.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/04_swiss_application/run.py all
```

Run the prepared one-row matched AR(1) reference locally and separately:

```bash
uv run python scripts/run_mcmc.py experiments/04_swiss_application/outputs/mcmc_manifest.csv
```

Then rebuild the table and plots with both the neural and MCMC results:

```bash
uv run python experiments/04_swiss_application/run.py summarize
uv run python experiments/04_swiss_application/run.py render
```

Stages: `prepare`, `evaluate`, `summarize`, `render`, `all`. MCMC is not an
experiment stage; it is handled only by the separate local script above.

The local `plot.py` writes the four square panels included by the manuscript;
the second render adds the MCMC bands to the existing neural curves. See the
[complete local MCMC workflow](../README.md#local-mcmc) for R setup, resuming,
output validation, and the cluster-to-local handoff.
