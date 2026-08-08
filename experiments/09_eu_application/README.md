# 09 — EU application

The script loads and smooths all 30 country series, writes one matched-MCMC input
per country, and samples the frozen CNN--LSTM and CFM models from Experiment 01.
It also writes `outputs/mcmc_manifest.csv`; run it as a Slurm array with
`scripts/run_mcmc_reference.R --manifest ...` before re-running `summarize` and
`render` if the MCMC overlays are required.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/09_eu_application/run.py all
```

Use `--smoke` on both commands for one country. Stages: `prepare`, `evaluate`,
`summarize`, `render`, `all`.

`plot.py` renders the appendix artifact as country-level reproduction-number
trajectories, ten countries per page. Completed country MCMC fits are overlaid
when present; the full configured run produces the manuscript's three pages.
