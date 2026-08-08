# 05 — Long-period rolling analysis

This experiment owns two models. It simulates long parent epidemics, takes
aligned W=42 crops without restarting the latent process, then explicitly trains
a CNN--LSTM+MAF and a CFM. Evaluation reloads those checkpoints, checks held-out
recovery, and assembles later-half rolling marginals over the Swiss series.

```bash
uv run python experiments/05_long_period_rolling/run.py all
uv run python experiments/05_long_period_rolling/run.py all --smoke
```

Stages: `prepare`, `train`, `evaluate`, `summarize`, `render`, `all`.

`plot.py` reproduces the two side-by-side long-period panels. If the sequential
reference summary is available as `outputs/mcmc_quantiles.csv`, with either
`date,target,q05,q50,q95` columns or the original paper export schema, it is
aligned by date and included as the green MCMC posterior. This is the paper's
older sequential MCMC export, not an output of the matched AR(1) Slurm runner.
After placing that file, run:

```bash
uv run python experiments/05_long_period_rolling/run.py render
uv run python experiments/07_horizon_scaling/run.py render
```
