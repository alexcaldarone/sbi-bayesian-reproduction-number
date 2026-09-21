# 06 — Computational cost

This benchmark times posterior sampling from the exact three checkpoints trained
in Experiment 01. Model loading, data preprocessing, and an explicit warm-up are
outside the timed region; CUDA is synchronized around every measured call.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/06_runtime/run.py all
```

Stages: `prepare`, `evaluate`, `summarize`, `all`.
