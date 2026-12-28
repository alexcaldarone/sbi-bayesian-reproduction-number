# Observation length

Figure 6 and Table 9 compare accuracy over 100, 200, 308, 400 and 500 days across three training seeds. [Experiment 06](../06_runtime/) reuses these models for timing.

For Table 7 and Figure 9, run the Python and R steps in [05](../05_long_period_rolling/) first. After [setup](../README.md#setup), run from the repository root.

```bash
uv run python experiments/07_horizon_scaling/run.py all
```

In `outputs/`, open `horizon_metrics.csv` and `horizon_accuracy_revised.pdf`. With the Swiss inputs available, the same command writes `swiss_long_agreement.csv` and `swiss_direct_vs_rolling.pdf`.
