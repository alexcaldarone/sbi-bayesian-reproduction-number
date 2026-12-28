# Switzerland over 100 days

Table 6 and Figure 7 compare three neural estimators and MCMC on the same rounded detections from 31 August to 8 December 2020.

After [setup](../README.md#setup), run the first Python command in [01](../01_paired_recovery/) once to train the models. Then run from the repository root.

```bash
d=experiments/04_swiss_application
uv run python "$d/run.py" all
uv run python "$d/run_mcmc.py"
uv run python "$d/run.py" summarize
uv run python "$d/run.py" render
```

In `outputs/`, open `table6.csv` and `swiss_fixed_matched.pdf`. The comparison measures agreement between methods because the true trajectories are unknown.
