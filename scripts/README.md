# scripts/

Driver scripts for simulating epidemic datasets, training the SBI / point estimators, and running comparisons. None of them are imports — they are entry points.

All Python scripts assume `PYTHONPATH=src` (so the package under `src/sbi_bayesianreproductionnumber/` is importable). The `.sh` wrappers set this for you.

## Common conventions

- `--config FILE` always points at a YAML under `configs/`.
- `--results-dir DIR` lets you append work to an existing timestamped dir under `results/`. Without it each script creates a fresh `results/YYYY-MM-DD-HHMM/`.
- `--dataset-path DIR` overrides whatever `dataset.path` is in the YAML. Used by the `.sh` wrappers to chain stages.
- `--num-sims N` truncates the loaded training set, useful for smoke runs.
- `--name STEM` controls the checkpoint filename (`<results-dir>/checkpoints/<stem>.pt`).
- Outputs land in `results/YYYY-MM-DD-HHMM/` (`checkpoints/`, `plots/`, `metrics.csv`, `config.json`). Datasets land in `data/simulated/YYYY-MM-DD-HHMM/` (`epidemics.csv`, `metadata.json`).

---

## Python scripts

### `simulate_dataset.py`
Simulate an epidemic dataset and persist it to CSV + JSON.

```
--config FILE           simulation YAML  (required)
--num-sims N            override config num_sims
--out-root DIR          alternate root (default: data/simulated/); timestamp appended
--out-dir DIR           override the full output dir (no timestamp appended)
```

Example:
```
PYTHONPATH=src python scripts/simulate_dataset.py \
  --config configs/simulation/poisson_main.yaml --num-sims 50000
```

### `train_npe.py` / `train_nle.py` / `train_nre.py`
Train flat-MAF SNPE / SNLE / SNRE on a Phase 1 dataset.

```
--config FILE           training YAML (e.g. configs/training/npe_flat.yaml)
--dataset-path DIR      override the YAML's dataset.path
--results-dir DIR       (optional) reuse an existing results dir
--num-sims N            truncate the loaded set
--name STEM             checkpoint file stem
```

Example:
```
PYTHONPATH=src python scripts/train_npe.py \
  --config configs/training/npe_flat.yaml \
  --dataset-path data/simulated/2026-06-05-1023 \
  --name npe
```

### `train_npe_embedded.py`
Train SNPE with a CNN + BiLSTM embedding (Phase 1 §12 of the notebook). Same flags as `train_npe.py`.

### `train_point_estimator.py`
Train the MLP point estimator for τ on a Phase 1 dataset. Same flags as `train_npe.py`.

### `train_phase2_l.py`
Train a Phase 2 model (L-path inference at fixed τ). The YAML's `method:` field decides:
- `method: npe`         → Variant A (sbi NSF on flat 127-dim L)
- `method: ar_l_flow`   → Variant B (custom autoregressive Gaussian flow)

```
--config FILE           training YAML (phase2_variant_a.yaml or phase2_variant_b.yaml)
--dataset-path DIR      Phase 2 dataset directory
--results-dir DIR
--num-sims N
--name STEM
```

Example:
```
PYTHONPATH=src python scripts/train_phase2_l.py \
  --config configs/training/phase2_variant_a.yaml \
  --dataset-path data/simulated/2026-06-05-1100 --name phase2_variant_a
```

### `train_phase3_l_tau.py`
Joint (L, τ) inference. `method: npe` → Variant A; `method: ar_l_tau_flow` → Variant B. Same flag surface as `train_phase2_l.py`.

### `compare_methods.py`
Run SBC-style evaluation over Phase 1 posteriors. Loads checkpoints from `<results-dir>/checkpoints/<name>.pt` for each method named in the YAML's `methods:` list; simulates fresh test sets per `test.observations`; writes `metrics.csv` + `plots/*.png`.

```
--config FILE           evaluation YAML (configs/evaluation/compare_main.yaml)
--results-dir DIR       directory whose checkpoints/ contains the .pt files
--test-n N              override n_obs_npe and n_obs_mcmc (for smoke runs)
```

Example:
```
PYTHONPATH=src python scripts/compare_methods.py \
  --config configs/evaluation/compare_main.yaml \
  --results-dir results/2026-06-05-1023
```

### `compare_phase2.py`
Phase 2 evaluation: held-out (L, D) coverage + L-band plots for Variant A and Variant B.

```
--dataset-path DIR      Phase 2 dataset directory (required)
--results-dir DIR       directory whose checkpoints/{phase2_variant_a,b}.pt live in
--n-test N              held-out trajectories (default 50)
--n-samples N           posterior samples per test obs (default 200)
--device cuda|cpu       (default: auto)
```

Example:
```
PYTHONPATH=src python scripts/compare_phase2.py \
  --dataset-path data/simulated/2026-06-05-1100 \
  --results-dir results/2026-06-05-1100
```

---

## Shell wrappers

### `run_phase1_all.sh`
Simulate Phase 1 data → train NPE + NLE + NRE → run `compare_methods.py`. Single-command end-to-end Phase 1 study.

```
./scripts/run_phase1_all.sh

# Env-var overrides:
SIM_CONFIG=configs/simulation/negbin_main.yaml ./scripts/run_phase1_all.sh
NPE_CFG=configs/training/npe_flat.yaml \
NLE_CFG=configs/training/nle.yaml \
NRE_CFG=configs/training/nre.yaml \
CMP_CFG=configs/evaluation/compare_main.yaml \
TS=2026-06-05-1500 \
  ./scripts/run_phase1_all.sh
```

Outputs `data/simulated/$TS/` and `results/$TS/` with checkpoints, plots, and `metrics.csv`.

### `run_phase2_all.sh`
Simulate Phase 2 data → train Variant A + Variant B → run `compare_phase2.py`.

```
./scripts/run_phase2_all.sh

# Switch to NegBin:
SIM_CONFIG=configs/simulation/phase2_negbin.yaml ./scripts/run_phase2_all.sh
```

Outputs `data/simulated/$TS/` and `results/$TS/{checkpoints/phase2_variant_{a,b}.pt, plots/phase2_L_band_*.png, plots/phase2_coverage.png, metrics.csv}`.

---

## Quick reference

| Want to … | Run |
|---|---|
| Generate a Phase 1 training set | `simulate_dataset.py --config configs/simulation/poisson_main.yaml` |
| Train one SBI method | `train_npe.py --config … --dataset-path …` |
| Run the whole Phase 1 comparison | `./scripts/run_phase1_all.sh` |
| Run the whole Phase 2 comparison | `./scripts/run_phase2_all.sh` |
| Evaluate a Phase 1 checkpoint by hand | `compare_methods.py --config … --results-dir …` |
| Evaluate a Phase 2 checkpoint by hand | `compare_phase2.py --dataset-path … --results-dir …` |
