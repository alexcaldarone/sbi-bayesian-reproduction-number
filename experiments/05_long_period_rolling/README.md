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
