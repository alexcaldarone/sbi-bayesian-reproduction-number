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

MCMC is intentionally local and separate from the neural Slurm jobs. Each
relevant experiment writes an `mcmc_manifest.csv`; run every fit in that file
sequentially with:

```bash
uv run python scripts/run_mcmc.py path/to/mcmc_manifest.csv
```

The Python script calls `run_mcmc_reference.R` once per manifest row. Re-running
the same command is safe because completed fits are skipped. The complete
cluster-to-local handoff and plotting commands are documented in the
[experiment MCMC workflow](../experiments/README.md#local-mcmc).
