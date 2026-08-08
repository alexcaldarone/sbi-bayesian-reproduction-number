# 07 — Horizon scaling

For every T in 100, 200, 308, 400, and 500, `prepare` simulates a frozen train
and test set. `train` fits independent BayesFlow and CFM models for each of three
training seeds (30 checkpoints total). `evaluate` reloads every checkpoint and
records recovery and inference time before seed aggregation.

```bash
uv run python experiments/07_horizon_scaling/run.py all
uv run python experiments/07_horizon_scaling/run.py all --smoke
```

Stages: `prepare`, `train`, `evaluate`, `summarize`, `render`, `all`.

The four functions in the local `plot.py` reproduce four distinct paper
figures: the 2x2 accuracy plot, the 2x2 compute plot, the five-row recovery
examples, and the 2x2 direct-versus-rolling Swiss comparison. The Swiss figure
uses Experiment 05's prepared long series and rolling posterior outputs. If
Experiment 05's separate sequential MCMC export is present, rerun `render` here
to add its green reference to the Swiss comparison.
