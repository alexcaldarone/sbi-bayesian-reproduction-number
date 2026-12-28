# Runtime

Table 5 combines the training times from [experiment 07](../07_horizon_scaling/) with new inference timings. Run 07 first, then run this command from the repository root.

```bash
uv run python experiments/06_runtime/run.py all
```

Open `outputs/computational_cost.csv` for the combined table and `outputs/inference_timings.csv` for individual timings and hardware. To recover the original timings, use the [saved results](../inputs/).
