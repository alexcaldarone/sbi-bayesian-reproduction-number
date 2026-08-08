# Paper experiments

Every numbered directory contains readable experiment code in `run.py`, the
paper plotting code in a local `plot.py`, and all scientific settings in
`config.yaml`. The active workflows simulate or load raw data, train when the
experiment owns a model, draw posteriors, compute summaries, and render the
same panel layout, method overlays, colours, date axes and filenames used by
the manuscript.

Smoke runs reduce only the data and optimization workload. Their render stage
keeps the manuscript's panel grid and exact PDF dimensions, leaving unavailable
panels blank so that layout regressions remain visible.

| Experiment | Paper result | Main output |
|---|---|---|
| `01_paired_recovery` | Paired T=100 recovery | `paired_t100_metrics.csv`, `simulated_recovery_all_methods.pdf` |
| `02_interventions` | Eight intervention settings | `intervention_results.csv`, `intervention_O4_method_comparison.pdf` |
| `03_count_misspecification` | Count-model misspecification | `misspecification_results.csv`, `gamma_100.pdf`, `gamma_10.pdf` |
| `04_swiss_application` | Fixed-period Swiss comparison | `swiss_comparison.csv`, four Swiss posterior PDFs |
| `05_long_period_rolling` | Long-period rolling analysis | `rolling_simulation.csv`, `long_period_posterior_comparison_W42.pdf` |
| `06_runtime` | Computational-cost table | `computational_cost.csv` |
| `07_horizon_scaling` | Horizon scaling and direct-vs-rolling comparison | Four horizon-scaling PDFs |
| `08_ar1_parameter_sensitivity` | Inferred AR(1) parameters | Three BayesFlow and three CFM sensitivity PDFs |
| `09_eu_application` | EU transfer appendix | `europe_R_bayesflow_cfm_mcmc.pdf` |

Four experiments train neural models:

- `01_paired_recovery`: shared T=100 CNN--LSTM, Transformer, and variable-length CFM.
- `05_long_period_rolling`: W=42 BayesFlow and CFM rolling models.
- `07_horizon_scaling`: independent BayesFlow and CFM models at each horizon and seed.
- `08_ar1_parameter_sensitivity`: three scalar-augmented BayesFlow models and
  three corresponding CFM models.

Experiments `02`, `03`, `04`, `06`, and `09` intentionally reuse the frozen
Experiment 01 models because they test intervention transfer, likelihood
misspecification, real-data transfer, or inference cost. Their scripts contain no
placeholder `train()` stage and report the exact prerequisite command if a model is
missing.

Run all tiny workflows, including real optimization and checkpoint reloads, with:

```bash
uv run python experiments/run_all.py --smoke
```

Run the full neural workflows locally in dependency order with:

```bash
uv run python experiments/run_all.py
```

On Slurm, one command submits all nine neural workflows with the required job
dependencies:

```bash
bash experiments/submit_all_slurm.sh
```

This command runs only the neural part. It never launches MCMC.

## Local MCMC

MCMC is a separate local workflow. It is never launched by
`experiments/submit_all_slurm.sh` or by an experiment's `all` stage.

Run every command below from the repository root. Install the two required R
packages once:

```bash
Rscript --vanilla -e \
  'install.packages(c("coda", "jsonlite"), repos="https://cloud.r-project.org")'
```

The versions used for the paper are recorded in `renv.lock` (`coda` 0.19-4.1
and `jsonlite` 2.0.0); the recorded R version is 4.5.2.

### 1. Bring the prepared experiment data back from the cluster

The `prepare` stage creates one canonical dataset for both the neural and MCMC
comparisons. It does not create MCMC inputs or launch MCMC. After the neural
Slurm jobs finish, copy each relevant experiment's complete `outputs/` directory
back into the same path on the local machine.

The experiment-local MCMC scripts read only these canonical prepared files:

| Experiment | Prepared input read by `run_mcmc.py` |
|---|---|
| 02 interventions | `outputs/datasets/O4.npz` |
| 03 misspecification | `outputs/datasets/*.npz` |
| 04 Swiss | `outputs/swiss_observations.npz` |
| 09 EU | `outputs/eu_observations.npz` |

Each MCMC script creates any required CSV input under its own
`outputs/mcmc_inputs/` directory. It does not load a neural checkpoint. The
other neural outputs are needed only when the combined table or figure is
rebuilt.

Use the full `outputs/` directories. The `.smoke/` datasets are only development
fixtures and are not the paper MCMC runs.

### 2. Run the matched MCMC fits locally

Run whichever paper comparisons you need:

```bash
uv run python experiments/02_interventions/run_mcmc.py
uv run python experiments/03_count_misspecification/run_mcmc.py
uv run python experiments/04_swiss_application/run_mcmc.py
uv run python experiments/09_eu_application/run_mcmc.py
```

Each script reads its own `config.yaml` and processes the required fits one at a
time. The expected number of local fits and their result locations are:

| Experiment | Fits | MCMC output |
|---|---:|---|
| 02 interventions | 1 | `experiments/02_interventions/outputs/mcmc/O4_case_000/` |
| 03 misspecification | 275 | `experiments/03_count_misspecification/outputs/mcmc/` |
| 04 Swiss | 1 | `experiments/04_swiss_application/outputs/mcmc/` |
| 09 EU | 30 | `experiments/09_eu_application/outputs/mcmc/<country>/` |

The model assumptions, seeds, AR(1) parameters, chain counts, warm-up, retained
samples, and output paths are explicit in the experiment's `run_mcmc.py` and
`config.yaml`. There is no generated MCMC configuration file.

Each completed fit contains `quantiles.csv`, `metadata.json`,
`chain_diagnostics.csv`, `chain_summary.csv`, `posterior_L.csv.gz`,
`posterior_I.csv.gz`, and `completed.flag`. `metadata.json` records the fully
resolved MCMC settings and whether the convergence gates passed. The terminal
also reports `converged=true` or `converged=false`.

The script is resumable: if it is interrupted, run the identical command again
and fits with `completed.flag` are skipped.

To list completed fits, for example for Experiment 03:

```bash
find experiments/03_count_misspecification/outputs/mcmc \
  -name completed.flag | wc -l
```

To list fits that did not satisfy the convergence gates:

```bash
find experiments/03_count_misspecification/outputs/mcmc \
  -name metadata.json \
  -exec grep -L '"converged": true' {} \;
```

### 3. Rebuild the tables and figures with MCMC

The neural run initially creates figures containing only BayesFlow and CFM. The
plotting code automatically reads completed MCMC outputs from `outputs/mcmc/`.
After local MCMC finishes, do not rerun training or evaluation; rerun only the
commands listed below.

```bash
# Experiment 02: adds MCMC metrics and the green O4 posterior
uv run python experiments/02_interventions/run.py summarize
uv run python experiments/02_interventions/run.py render

# Experiment 03: adds converged MCMC metrics and the paper MCMC bands
uv run python experiments/03_count_misspecification/run.py summarize
uv run python experiments/03_count_misspecification/run.py render

# Experiment 04: adds MCMC to the Swiss table and four Swiss figures
uv run python experiments/04_swiss_application/run.py summarize
uv run python experiments/04_swiss_application/run.py render

# Experiment 08 reuses Experiment 04's Swiss comparison table
uv run python experiments/08_ar1_parameter_sensitivity/run.py render

# Experiment 09: adds the available country-level MCMC trajectories
uv run python experiments/09_eu_application/run.py summarize
uv run python experiments/09_eu_application/run.py render
```

This updates the existing CSV and PDF files in place. A render performed before
MCMC remains a valid neural-only figure; a render performed after these steps
contains both neural and MCMC results.

### Long-period sequential MCMC

The MCMC curve in the long-period panels of Experiments 05 and 07 is the paper's
older sequential-MCMC export. It is not produced by the matched AR(1) runner
above. Place that released result at
`experiments/05_long_period_rolling/outputs/mcmc_quantiles.csv`, then run:

```bash
uv run python experiments/05_long_period_rolling/run.py render
uv run python experiments/07_horizon_scaling/run.py render
```

Without that file, these two panels intentionally contain only the neural
methods.

Fresh training reproduces the paper's methodology and plotting specification,
but stochastic training can change the numerical posterior curves.
