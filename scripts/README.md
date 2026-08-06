# Reusable commands

Exact paper workflows are the explicit `run.py` files under `experiments/`. These
small CLIs are useful for training or evaluating one model outside those recipes:

```bash
uv run python scripts/simulate.py \
  --config experiments/01_paired_recovery/config.yaml \
  --output outputs/paired_train.npz

uv run python scripts/train_bayesflow.py \
  --dataset outputs/paired_train.npz \
  --config experiments/01_paired_recovery/config.yaml \
  --architecture cnn_lstm \
  --output outputs/bayesflow.pkl

uv run python scripts/train_cfm.py \
  --dataset outputs/paired_train.npz \
  --config experiments/01_paired_recovery/config.yaml \
  --output outputs/cfm.pt

uv run python scripts/evaluate.py \
  --checkpoint outputs/bayesflow.pkl \
  --dataset outputs/paired_test.npz \
  --output outputs/evaluation.json
```

`simulate.sh`, `train_bayesflow.sh`, and `train_cfm.sh` are the corresponding
Slurm wrappers. `run_mcmc_reference.R` executes one matched AR(1) reference fit,
directly or from a manifest row.
