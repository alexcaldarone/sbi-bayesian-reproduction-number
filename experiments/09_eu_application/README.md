# EU/EEA countries

Figures 10–12 compare BayesFlow, CFM and MCMC for 30 countries from 31 August to 8 December 2020.

After [setup](../README.md#setup), run the first Python command in [01](../01_paired_recovery/) once to train the models. Then run from the repository root.

```bash
d=experiments/09_eu_application
uv run python "$d/run.py" all
uv run python "$d/run_mcmc.py"
uv run python "$d/run.py" summarize
uv run python "$d/run.py" render
```

In `outputs/`, open `eu_posterior_summary.csv` and the three-page `europe_R_bayesflow_cfm_mcmc.pdf`. See the [saved diagnostics](../inputs/figure_diagnostics.csv) for the fits shown in the paper.
