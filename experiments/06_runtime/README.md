# 06 — Computational cost

Rebuilds Table `computational-cost` with one workflow for CNN–LSTM+MAF, Transformer+MAF, CFM and matched MCMC.

```bash
uv run python experiments/06_runtime/run.py all
uv run python experiments/06_runtime/run.py all --smoke
```

Training, checkpoint loading and preprocessing are excluded from posterior-sampling timings; CUDA runs must synchronize around the timed region.
