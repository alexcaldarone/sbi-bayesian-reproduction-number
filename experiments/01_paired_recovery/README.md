# 01 — Paired T=100 recovery

Rebuilds Table `paired-t100` and `simulated_recovery_all_methods.pdf` from one shared held-out set for CNN–LSTM+MAF, Transformer+MAF, CFM and matched MCMC.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/01_paired_recovery/run.py all --smoke
```

Stages are `prepare`, `train`, `evaluate`, `summarize`, and `render`. Frozen inputs are logical IDs in `config.yaml` and `../manifest.yaml`.
