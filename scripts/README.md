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
Slurm wrappers.

MCMC is intentionally local and separate from the neural Slurm jobs. Experiments
02, 03, 04, and 09 each contain an explicit `run_mcmc.py`, for example:

```bash
uv run python experiments/04_swiss_application/run_mcmc.py
```

Each experiment script prepares its own R inputs from the canonical experiment
dataset and calls `scripts/run_mcmc_reference.R` once per local fit. Re-running
the same command is safe because completed fits are skipped. The complete
cluster-to-local handoff and plotting commands are documented in the [experiment
MCMC workflow](../experiments/README.md#local-mcmc).
