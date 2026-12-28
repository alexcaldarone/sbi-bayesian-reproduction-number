# Running the experiments

To [rebuild the paper from saved results](../README.md#reproduce-the-paper), use `experiments/reproduce.py`. The commands below generate new results. Run them from the repository root in Bash.

## Setup

Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
```

For MCMC, install R 4.5.2 and restore the packages in [renv.lock](../renv.lock). Repeat the export in each new shell.

```bash
export R_LIBS_USER="$PWD/.cache/R-library"
Rscript --vanilla src/R/install_packages.R
Rscript --vanilla src/R/install_packages.R --check
```

## Small CPU test

Run all nine Python workflows with tiny datasets. Outputs go to each study's `.smoke/` directory.

```bash
uv run python experiments/run_all.py --smoke
uv run python experiments/check_results.py --smoke
```

To include MCMC, run the following after the Python test. The short chains only test that the steps work together.

```bash
for d in experiments/0[1-4]_* experiments/09_*; do
  uv run python "$d/run_mcmc.py" --smoke
  uv run python "$d/run.py" summarize --smoke
  uv run python "$d/run.py" render --smoke
done
Rscript --vanilla experiments/05_long_period_rolling/run_mcmc.R --smoke
uv run python experiments/check_results.py --smoke --with-reference
```

## Full run

For one study, follow its [instructions](../README.md#run-new-experiments). Each study reads its own `config.yaml` and writes to its own `outputs/`. Full training uses CUDA by default. Allow tens of GB for the chains.

`run_all.py` runs the Python studies in dependency order. It trains new models where needed and reuses them in later studies. After MCMC finishes, `summarize` and `render` combine the estimates without retraining.

```bash
uv run python experiments/run_all.py
for d in experiments/0[1-4]_* experiments/09_*; do
  uv run python "$d/run_mcmc.py"
done
uv run python experiments/01_paired_recovery/run_mcmc.py --examples
Rscript --vanilla experiments/05_long_period_rolling/run_mcmc.R
for d in experiments/0[1-4]_* experiments/07_* experiments/09_*; do
  uv run python "$d/run.py" summarize
  uv run python "$d/run.py" render
done
uv run python experiments/check_results.py --with-reference
```

Use `run_mcmc.py --plan` to list fits and `--dataset` to select one. Repeat the same Python MCMC command to resume interrupted chains. Combined results require every scheduled fit. The checker reports convergence problems separately from missing files.

## Optional tools

- **Tests.** Run `uv run pytest` and `Rscript --vanilla tests/evaluation/test_ar1.R`.
- **Slurm.** Review each `run_slurm.sh` before running `bash experiments/submit_all_slurm.sh`. It submits the neural jobs only. If `PAPER_OUTPUT_ROOT` or `SCRATCH` is set, the helper moves output directories to shared storage and symlinks them. Run the MCMC and reporting steps above after the jobs finish.
