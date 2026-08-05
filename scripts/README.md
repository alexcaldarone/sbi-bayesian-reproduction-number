# Reusable commands

The reusable CLI surface is intentionally small. Exact paper recipes live in `experiments/`.

```bash
uv run python scripts/simulate.py --config experiments/01_paired_recovery/config.yaml --output artifacts/paired_train.npz
uv run python scripts/train_bayesflow.py --dataset artifacts/paired_train.npz --config experiments/01_paired_recovery/config.yaml --output artifacts/bayesflow.pkl
uv run python scripts/train_cfm.py --dataset artifacts/paired_train.npz --config experiments/01_paired_recovery/config.yaml --output artifacts/cfm.pt
uv run python scripts/evaluate.py --checkpoint artifacts/bayesflow.pkl --dataset artifacts/paired_test.npz --output outputs/evaluation.json
uv run python scripts/fetch_artifacts.py --artifact-id bayesflow_cnn_t100
```

`simulate.sh`, `train_bayesflow.sh`, and `train_cfm.sh` are the corresponding Slurm wrappers. `run_mcmc_reference.R` executes the matched AR(1) MCMC manifest. No command creates timestamp-named output directories; callers choose explicit, logical paths.
