# 04 — Fixed-period Swiss application

`prepare` loads and smooths the declared Swiss dates from `data/raw/`.
`evaluate` draws from the three Experiment 01 posteriors. The neural networks are
not fitted to Swiss observations. The neural `all` stage does not run MCMC.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/04_swiss_application/run.py all
```

Submit the prepared one-row matched AR(1) reference separately:

```bash
sbatch --array=0 scripts/run_mcmc_reference.sh \
  experiments/04_swiss_application/outputs/mcmc_manifest.csv
```

Then rebuild the table and plots with both the neural and MCMC results:

```bash
uv run python experiments/04_swiss_application/run.py summarize
uv run python experiments/04_swiss_application/run.py render
```

Stages: `prepare`, `evaluate`, `mcmc`, `summarize`, `render`, `all`.
The local `mcmc` stage remains available as a non-Slurm equivalent:
`uv run python experiments/04_swiss_application/run.py mcmc`.

The local `plot.py` writes the four square panels included by the manuscript;
the second render adds the MCMC bands to the existing neural curves.
