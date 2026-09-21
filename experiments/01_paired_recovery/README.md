# 01 — Paired T=100 recovery

This is the source of the shared paper checkpoints. `prepare` simulates the
100,000 fixed-length BayesFlow examples, the independent variable-length CFM
examples (T uniformly sampled from 60 to 180), and the paired held-out set.
`train` contains the actual CNN--LSTM+MAF, Transformer+MAF, and CFM optimization
calls and writes checkpoints under `outputs/checkpoints/`.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/01_paired_recovery/run.py all --smoke
```

Stages: `prepare`, `train`, `evaluate`, `summarize`, `render`, `all`.

`plot.py` contains the explicit 2x2 calendar-date layout used for the paper's
four held-out BayesFlow recovery examples. `run.py render` calls it directly.
