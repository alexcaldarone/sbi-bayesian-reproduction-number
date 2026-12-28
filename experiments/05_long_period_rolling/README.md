# Switzerland over 308 days

This study fits the rolling neural models and sequential MCMC in 42-day windows.

After [setup](../README.md#setup), run from the repository root.

```bash
uv run python experiments/05_long_period_rolling/run.py all
Rscript --vanilla experiments/05_long_period_rolling/run_mcmc.R
```

Next run [07](../07_horizon_scaling/) to add the direct neural estimates and produce Table 7 and Figure 9.

The two approaches use different priors, starting conditions and preprocessing. The comparison measures agreement between their daily estimates.
