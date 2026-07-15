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

The rolling workflow trains fixed-width posteriors on crops from long parent
epidemics and applies them to every moving window. For the ablation, use
`scripts/simulate_rolling_window_ablation.sh` to generate W=42, 70, and 100
datasets with a common 21-day retained region. Outputs are day-wise posterior marginals; sample
columns from different days are not coherent full trajectories.

```bash
# Slurm opens log files before the job script starts.
mkdir -p logs

# 1. Shared crop dataset (prints its timestamped output directory)
sbatch scripts/simulate_rolling_window_dataset.sh

# Ablation populations (one array task per W; 100k/10k crops by default)
sbatch scripts/simulate_rolling_window_ablation.sh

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

### Diagnostics / experiments
`prior_predictive_check.py`, `sbc_*`, `experiment_*`, `train_sbi_ou.py`, and
`real_data_based_epidemic.py` are standalone research/diagnostic scripts.

### Paired intervention/MCMC comparison

`experiment_intervention_mcmc_comparison.py` evaluates the frozen BayesFlow
CNN--LSTM+MAF and flow-matching posteriors on the same O1--O8 OU-intervention
datasets as two matched MCMC references.  Preparation is separate from the
expensive R fits so that the manifest can be submitted as an array:

```bash
python scripts/experiment_intervention_mcmc_comparison.py \
  --stage prepare --output-dir results/final_intervention
sbatch --array=0-474 scripts/run_mcmc_reference.sh \
  --manifest "$PWD/results/final_intervention/mcmc_manifest.csv"
python scripts/experiment_intervention_mcmc_comparison.py \
  --stage neural --output-dir results/final_intervention
python scripts/experiment_intervention_mcmc_comparison.py \
  --stage summarize --output-dir results/final_intervention
```

The default manifest contains 400 AR(1) fits (assumed and intervention-specific
means) and 75 random-walk sensitivity fits for O1, O4, and O8.  Every row points
to the paired `D`, `L`, and `I` realization and records the deterministic seed.
The summary writes central 90% (q05/q50/q95) trajectory metrics, CRPS,
break-window/detection-lag diagnostics, neural-vs-MCMC Wasserstein agreement,
convergence diagnostics, and date-labelled simulation/recovery figures.

### Runtime benchmarks

`benchmark_runtime.py` measures simulator throughput and frozen-neural posterior sampling
after a warm-up, and aggregates timing metadata from completed MCMC fits. It writes a
machine-readable JSON bundle, a flat CSV, and an amortization break-even estimate. Pass
training metrics/config files (in BayesFlow, then flow-matching order) or explicit training
seconds to include one-off training costs:

```bash
sbatch scripts/benchmark_runtime.sh \
  --bayesflow-checkpoint results/<sbi-run>/checkpoints/posterior.pkl \
  --flow-matching-checkpoint results/<flow-run>/checkpoints/flow_matching_li.pt \
  --mcmc-root results/final_intervention/mcmc \
  --training-metadata results/<sbi-run>/sbc_ou_li_metrics.json \
  --training-metadata results/<flow-run>/flow_matching_metrics.json \
  --output-dir results/runtime_benchmark
```

Timing excludes plotting and serialization. The MCMC summary retains convergence-failure
counts and wall/CPU summaries, so failed fits are not silently treated as valid reference
timings.

Use `--smoke` for one O1 dataset and tiny neural/MCMC settings.  The MCMC array
runner is resumable: a row with `completed.flag` is skipped unless
`--resume false` is supplied.

---

## Quick reference

| Want to … | Run |
|---|---|
| Generate a training set | `simulate_dataset.py --config configs/simulation/poisson_main.yaml` |
| Train the joint model | `train_joint.py --config configs/training/joint.yaml --dataset-path …` |
| Train the factorized model | `train_factorized.py --config configs/training/factorized.yaml --dataset-path …` |
| Compare the two | `compare_models.py --dataset-path … --joint-ckpt … --factorized-ckpt …` |
| Recover (L, I) on EU data | `eu_li_ou_pipeline.py --countries all` |
