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

### Three-method EU posterior comparison

`evaluate_eu_mcmc_bayesflow.py --stage three` reuses the stored EU detections,
BayesFlow posterior draws, and matched MCMC fits, then samples the frozen
conditional flow-matching model and produces a new three-method comparison.
The original two-method artifacts under `results/eu_mcmc_bayesflow/` are read
only; new caches, plots, and metrics are written to
`results/eu_mcmc_bayesflow_cfm_mcmc/`.

Run locally (use `cuda` instead of `cpu` when available):

```bash
.venv/bin/python scripts/evaluate_eu_mcmc_bayesflow.py \
  --stage three \
  --source-dir results/eu_mcmc_bayesflow \
  --three-method-output-dir results/eu_mcmc_bayesflow_cfm_mcmc \
  --mcmc-dir-name mcmc_main_settings \
  --n-post 1000 --n-ode-steps 100 --sample-batch 16 \
  --device cpu \
  --include-nonconverged-mcmc
```

Run the same evaluation on one Slurm GPU:

```bash
sbatch scripts/evaluate_eu_cfm_comparison.sh
```

Completed country caches are reused automatically. Pass
`--overwrite-flow-matching` only when the conditional flow-matching draws
should be regenerated.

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
### `build_paper_artifacts.py`
Build the date-aligned figures and CSV/LaTeX tables used by the simulated-data, Swiss-data,
inferred-innovation-variance, and intervention results sections. It consumes existing runs and
caches any missing real-data BayesFlow infection samples; it does not train a model.

```bash
MPLCONFIGDIR=/tmp/matplotlib PYTHONPATH=.:src \
  .venv/bin/python scripts/build_paper_artifacts.py \
  --output-dir results/paper_artifacts
```

For the Swiss overlays, the script selects only rows labelled `method == "MCMC"` and takes the
pointwise mean of their stored center/lower/upper summaries. This is explicitly labelled as an
average MCMC posterior summary, not as a posterior pooled from draws. BayesFlow, all-conditional
flow matching, direct conditional flow matching, MCMC, and the JSON reference are cropped to their
common calendar dates separately for R and I. The script also builds held-out and intervention
figures with the direct flow-matching checkpoint. It evaluates one reproducible trajectory per
available intervention scenario with each frozen posterior; reduce `--n-intervention-post` or
`--n-flow-post` for a quick diagnostic.

### `benchmark_posterior_runtime.py`
Benchmark posterior sampling from frozen BayesFlow and direct flow-matching checkpoints on
the preprocessed Swiss observation window. Checkpoint loading, preprocessing, and training are
excluded; CUDA calls are synchronized and generated draws are transferred to CPU inside the
timed region. The script writes repeated timings, an aggregate table, and hardware metadata.

```bash
sbatch scripts/benchmark_posterior_runtime.sh \
  --bayesflow-run "CNN-LSTM + MAF=results/<bayesflow-run>" \
  --flow-matching-run "Direct flow matching=results/<flow-run>" \
  --sample-counts 100,1000,2000 --repeats 5 --n-ode-steps 100
```

### `evaluate_paired_t100.py`
Run the main paper comparison on one shared set of 200 held-out `T=100`
epidemics. Both frozen models receive the same detections and return 2,000 joint
posterior draws. Outputs include a tidy table for `L`, `R`, and `log1p(I)`,
per-day diagnostics, and paired recovery figures.

```bash
sbatch scripts/evaluate_paired_t100.sh \
  --bayesflow-run results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf \
  --flow-matching-run results/2026-07-12-1745-flow-matching-ou-li-6837651
```

Once the unbiased-transformer run is complete, append
`--bayesflow-transformer-run results/<run>` to evaluate it on the identical
paired test set; it is omitted entirely when that flag is absent.

### `eval_length_sweep_flow_matching.py`
Evaluate the same frozen flow-matching checkpoint separately at
`T=60,80,100,120,140,160,180`. This is a supporting variable-length diagnostic,
not the principal model comparison.

```bash
sbatch scripts/eval_length_sweep_flow_matching.sh \
  --checkpoint results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt
```

### `evaluate_flow_ode_sensitivity.py`
Check that flow-matching posterior metrics have stabilized at the 100 Euler
steps used in the paper.

```bash
sbatch scripts/evaluate_flow_ode_sensitivity.sh \
  --flow-matching-run results/2026-07-12-1745-flow-matching-ou-li-6837651
```

For the paired intervention appendix, first evaluate the current flow-matching
checkpoint on the same scenarios and settings as the existing BayesFlow run:

```bash
sbatch scripts/experiment_scripted_intervention.sh \
  --model flow_matching \
  --checkpoint results/2026-07-12-1745-flow-matching-ou-li-6837651/checkpoints/flow_matching_li.pt \
  --scenario O1,O2,O3,O4,O5,O6,O7,O8 \
  --lam0 120 --phi 0.95 --sigma 0.08 \
  --n-test 200 --n-post 500 --n-ode-steps 100
```

Pass that result directory to `build_paper_artifacts.py` with
`--flow-intervention-run`. The builder deliberately does not fall back to an
older flow-matching checkpoint.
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

### Paired Poisson/negative-binomial misspecification

`experiment_poisson_negbin_misspec.py` reuses each accepted latent path across
the Poisson baseline and the negative-binomial settings
`gamma={1000,300,100,30,10}`.  The neural checkpoints and the assumed MCMC fit
use Poisson; the oracle MCMC fit uses the generating gamma.  Random-walk fits
are included only for Poisson, gamma=100, and gamma=10.  The default manifest
has 400 rows (25 datasets per setting) and is resumable through the same MCMC
runner:

```bash
python scripts/experiment_poisson_negbin_misspec.py \
  --stage prepare --output-dir results/final_negbin
sbatch --array=0-399 scripts/run_poisson_negbin_mcmc.sh \
  results/final_negbin/mcmc_manifest.csv
python scripts/experiment_poisson_negbin_misspec.py \
  --stage neural --output-dir results/final_negbin \
  --bayesflow-checkpoint results/<bayesflow>/checkpoints/posterior.pkl \
  --flow-matching-checkpoint results/<flow>/checkpoints/flow_matching_li.pt
python scripts/experiment_poisson_negbin_misspec.py \
  --stage summarize --output-dir results/final_negbin
```

The misspecification benchmark is simulation-only: a Swiss Poisson-versus-
negative-binomial fit is a sensitivity analysis, not a validation result,
because the real observation law and its gamma are unknown.

### Smoothness prior shift

`experiment_smoothness_ood.py` evaluates frozen checkpoints at
`phi={0.95,0.975,0.99}` while preserving the stationary marginal variance.
It writes paired trajectory metrics, roughness and high-frequency-power ratios,
and representative date-labelled posterior plots.  No MCMC is needed for this
controlled neural generalization experiment:

```bash
sbatch scripts/experiment_smoothness_ood.sh \
  --bayesflow-checkpoint results/<bayesflow>/checkpoints/posterior.pkl \
  --flow-matching-checkpoint results/<flow>/checkpoints/flow_matching_li.pt
```

### Prefix-aware sequential inference

Train the fixed-dimensional, explicitly masked BayesFlow comparator with
random observed prefixes uniformly distributed from 60 through 100 days, then
compare it with the variable-length flow-matching checkpoint:

```bash
sbatch scripts/train_prefix_bayesflow_li.sh --n-sims 100000
sbatch scripts/evaluate_prefix_forecast_comparison.sh \
  --prefix-checkpoint results/<prefix-run>/checkpoints/prefix_posterior.pkl \
  --flow-matching-checkpoint results/<flow>/checkpoints/flow_matching_li.pt
```

The evaluator writes separate R and I grids for cutoffs 60, 70, 80, 90, and
100 (plus a five-day supplementary grid), and predictive CRPS/coverage for
horizons 1--14.  All neural and MCMC bands in these final experiment scripts
use q05/q50/q95.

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
counts, wall/CPU summaries, and derived CPU-hours, so failed fits are not silently treated
as valid reference timings.  Runtime simulation inputs default to the smooth OU mean;
set `--mean-kind flat` only when benchmarking a checkpoint trained with the flat mean.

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
