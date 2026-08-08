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

Run the full workflows in dependency order with:

```bash
uv run python experiments/run_all.py
```

The optional R reference is intentionally a separate expensive stage. Experiment
04 exposes `mcmc`; Experiments 02, 03, and 09 prepare inputs/manifests for
`scripts/run_mcmc_reference.R` and their Slurm arrays.

Fresh training reproduces the paper's methodology and plotting specification,
but stochastic training can change the numerical posterior curves.
