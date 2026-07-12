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

---

## Quick reference

| Want to … | Run |
|---|---|
| Generate a training set | `simulate_dataset.py --config configs/simulation/poisson_main.yaml` |
| Train the joint model | `train_joint.py --config configs/training/joint.yaml --dataset-path …` |
| Train the factorized model | `train_factorized.py --config configs/training/factorized.yaml --dataset-path …` |
| Compare the two | `compare_models.py --dataset-path … --joint-ckpt … --factorized-ckpt …` |
| Recover (L, I) on EU data | `eu_li_ou_pipeline.py --countries all` |
