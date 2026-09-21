# 09 — EU application

The neural script loads and smooths all 30 country series and samples the frozen
CNN--LSTM and CFM models from Experiment 01. The neural `all` stage does not
prepare or launch MCMC.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/09_eu_application/run.py all
```

Use `--smoke` on both commands for one country. Stages: `prepare`, `evaluate`,
`summarize`, `render`, `all`.

Run the 30 matched references separately, then rebuild the summary and figure:

```bash
uv run python experiments/09_eu_application/run.py prepare  # skip if `all` already ran
uv run python experiments/09_eu_application/run_mcmc.py
uv run python experiments/09_eu_application/run.py summarize
uv run python experiments/09_eu_application/run.py render
```

`run_mcmc.py` creates one R input CSV from each saved country series; no MCMC
input files need to be prepared by hand.

`plot.py` renders the appendix figure as country-level reproduction-number
trajectories, ten countries per page. Completed country MCMC fits are overlaid
when present; the full configured run produces the manuscript's three pages.
See the [complete local MCMC workflow](../README.md#local-mcmc) for R setup,
resuming, output validation, and the cluster-to-local handoff.
