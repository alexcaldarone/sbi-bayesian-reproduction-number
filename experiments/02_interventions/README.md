# Interventions

Table 3 compares BayesFlow, CFM and MCMC on 25 epidemics in each of eight intervention settings. Figure 4 shows case 006 from O3.

After [setup](../README.md#setup), run the first Python command in [01](../01_paired_recovery/) once to train the models. Then run from the repository root.

```bash
d=experiments/02_interventions
uv run python "$d/run.py" all
uv run python "$d/run_mcmc.py"
uv run python "$d/run.py" summarize
uv run python "$d/run.py" render
```

In `outputs/`, open `intervention_results.csv` and `intervention_O3_method_comparison.pdf`. See `diagnostics.csv` for mixing checks.
