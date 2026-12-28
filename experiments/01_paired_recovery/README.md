# Baseline recovery

Table 2 compares three neural estimators and MCMC on the same 25 held-out epidemics. Figure 3 uses four separate simulations. Experiments 02–04 and 09 reuse the trained neural models.

After [setup](../README.md#setup), run from the repository root.

```bash
d=experiments/01_paired_recovery
uv run python "$d/run.py" all
uv run python "$d/run_mcmc.py"
uv run python "$d/run_mcmc.py" --examples
uv run python "$d/run.py" summarize
uv run python "$d/run.py" render
```

The first MCMC command runs the 25 table cases. The second runs the four figure examples. Add `--plan` to either command to list jobs without fitting.

In `outputs/`, open `paired_t100_metrics.csv` and `simulated_recovery_all_methods.pdf`. The same folder contains `checkpoints/` and `datasets/case_ids.json`.
