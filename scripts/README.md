# scripts/

Driver scripts for simulating epidemic datasets, training the two sequence estimators, and
running comparisons. None of them are imports — they are entry points.

All Python scripts assume `PYTHONPATH=src` (so the package under
`src/sbi_bayesianreproductionnumber/` is importable). The `.sh` wrappers set this for you.

The repository estimates the full latent log-R path `L` together with the random-walk
innovation variance `τ²` (InverseGamma prior). There are two interchangeable models behind
a common base (`models.estimators.BaseSequenceEstimator`):

- **joint** (`JointSequenceEstimator`) — estimates the whole `(L, τ²)` sequence at once
  with a single sbi normalizing flow.
- **factorized** (`FactorizedSequenceEstimator`) — estimates the same target via the
  autoregressive factorization `p(L, τ² | D)` (`LTauFlow`).

A third specialization, `LIFlow`, additionally recovers the latent infection trajectory `I`
(used by the EU real-data pipeline).

## Common conventions

- `--config FILE` always points at a YAML under `configs/`.
- `--results-dir DIR` lets you append work to an existing timestamped dir under `results/`.
  Without it each script creates a fresh `results/YYYY-MM-DD-HHMM/`.
- `--dataset-path DIR` overrides whatever `dataset.path` is in the YAML.
- `--num-sims N` truncates the loaded training set, useful for smoke runs.
- `--name STEM` controls the checkpoint filename stem.
- Datasets land in `data/simulated/YYYY-MM-DD-HHMM/` (`epidemics.csv`, `metadata.json`),
  laid out as `tau2, log_R0, L_0..L_{N_DYN-1}, [I_0..], D_0..D_{T-1}`.

---

## Python scripts

### `simulate_dataset.py`
Simulate an epidemic dataset and persist it to CSV + JSON. `τ² ~ InverseGamma`; the
simulator consumes `τ = sqrt(τ²)`. `store_I: true` in the config also records `I`.

```
--config FILE           simulation YAML  (required)
--num-sims N            override config num_sims
--out-root DIR          alternate root (default: data/simulated/); timestamp appended
--out-dir DIR           override the full output dir (no timestamp appended)
```

```
PYTHONPATH=src python scripts/simulate_dataset.py \
  --config configs/simulation/poisson_main.yaml --num-sims 50000
```

### `train_joint.py`
Train the **joint** estimator (sbi flow over flat `[L, τ²]`). Saves the pickled sbi
posterior to `<results>/checkpoints/<name>.pkl`.

```
PYTHONPATH=src python scripts/train_joint.py \
  --config configs/training/joint.yaml \
  --dataset-path data/simulated/<ts> --name joint
```

### `train_factorized.py`
Train the **factorized** estimator (`LTauFlow`). Saves the flow `{state_dict, ctor}` to
`<results>/checkpoints/<name>.pt`. Same flag surface as `train_joint.py`; uses
`configs/training/factorized.yaml`.

### `train_li.py`
Train `LIFlow` to jointly recover `(L, I)`. Requires a dataset built with `store_I: true`.
Uses `configs/training/li_flow.yaml`.

### `compare_models.py`
Held-out comparison of the joint and factorized estimators: per-timestep `L` coverage, a
trajectory summary, and an `L`-band plot per model.

```
PYTHONPATH=src python scripts/compare_models.py \
  --dataset-path data/simulated/<ts> \
  --joint-ckpt results/<ts>/checkpoints/joint.pkl \
  --factorized-ckpt results/<ts>/checkpoints/factorized.pt
```

### `eu_li_ou_pipeline.py`
End-to-end `LIFlow` pipeline on the ECDC EU data: simulate (OU latent) → train → apply per
country → plot. See its `--help`.

### Neural Kunsch--Sigrist rolling windows

The rolling workflow trains fixed 42-day posteriors on crops from long parent
epidemics and applies them to every moving window. It retains only the later 21
latent days from each new window. Outputs are day-wise posterior marginals; sample
columns from different days are not coherent full trajectories.

```bash
# Slurm opens log files before the job script starts.
mkdir -p logs

# 1. Shared crop dataset (prints its timestamped output directory)
sbatch scripts/simulate_rolling_window_dataset.sh

# 2. Train all four LI models in independent Slurm array jobs
sbatch --array=0-3 scripts/train_rolling_window_li.sh \
  --dataset data/simulated/rolling_windows/<timestamp>

# 3. Evaluate one or more resulting checkpoints, including Swiss rolling inference
sbatch scripts/evaluate_rolling_window_li.sh \
  --dataset data/simulated/rolling_windows/<timestamp> \
  --checkpoint flow_matching=results/.../flow_matching.pt \
  --checkpoint ar_li=results/.../ar_li.pt
```

All three Python entry points provide `--smoke`. The simulator and evaluation
screen the requested length grid and write their full configuration alongside
metrics, checkpoints, source-window metadata, and plots.

### Fixed-horizon scaling experiment

This workflow trains separate fixed-horizon \textit{BayesFlow} CNN--BiLSTM--MAF
and conditional flow-matching (CFM) posteriors at
`T=100,200,308,400,500`. It is independent of the rolling-window workflow.
Every method and training seed at a given horizon reads the same frozen train,
validation, and test tensors.

```bash
mkdir -p logs

# Submit simulation, 30 neural training jobs, 30 evaluations, and aggregation.
bash scripts/submit_horizon_scaling.sh
```

The deterministic outputs are written below
`data/simulated/horizon_scaling/Txxxx` and
`results/horizon_scaling/{models,evaluation,summary}`. Completed tasks are
resumable through their `completed.flag` files. The summary directory contains
per-epidemic metrics, seed-aware bootstrap standard errors, timing tables, and
paper-ready PDF/PNG figures.

After a rolling-window evaluation has completed, its marginal curve can be
added to the optional direct-versus-rolling Swiss figure by rerunning only the
summary job:

```bash
sbatch scripts/summarize_horizon_scaling.sh \
  --rolling-marginal "BayesFlow=results/rolling_window_evaluation/<run>/swiss_discrete_nf_marginals.csv" \
  --rolling-marginal "CFM=results/rolling_window_evaluation/<run>/swiss_flow_matching_marginals.csv"
```

Run the optional `T=1000` stress test separately after the default grid has
completed:

```bash
HORIZONS=1000 bash scripts/submit_horizon_scaling.sh
```

A local end-to-end smoke run can be assembled from the individual Python
entry points using `--smoke`; the flag reduces network size, epochs, posterior
draws, timing repetitions, and split sizes while preserving all output paths
and checkpoint reload steps.

### Diagnostics / experiments
`prior_predictive_check.py`, `sbc_*`, `experiment_*`, `train_sbi_ou.py`, and
`real_data_based_epidemic.py` are standalone research/diagnostic scripts.

---

## Quick reference

| Want to … | Run |
|---|---|
| Generate a training set | `simulate_dataset.py --config configs/simulation/poisson_main.yaml` |
| Train the joint model | `train_joint.py --config configs/training/joint.yaml --dataset-path …` |
| Train the factorized model | `train_factorized.py --config configs/training/factorized.yaml --dataset-path …` |
| Compare the two | `compare_models.py --dataset-path … --joint-ckpt … --factorized-ckpt …` |
| Recover (L, I) on EU data | `eu_li_ou_pipeline.py --countries all` |
