# Count misspecification

Table 4 compares Poisson and negative-binomial simulations for 25 shared trajectories of the reproduction number. All methods assume Poisson renewal. Figure 5 shows two settings for case 000.

After [setup](../README.md#setup), run the first Python command in [01](../01_paired_recovery/) once to train the models. Then run from the repository root.

```bash
d=experiments/03_count_misspecification
uv run python "$d/run.py" all
uv run python "$d/run_mcmc.py"
uv run python "$d/run.py" summarize
uv run python "$d/run.py" render
```

In `outputs/`, open `misspecification_results.csv` and `negative_binomial.pdf`. See `by_case.csv` for paired results.
