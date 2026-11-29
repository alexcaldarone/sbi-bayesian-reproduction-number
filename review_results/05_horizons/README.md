# Saved horizon evidence — comments 15, 8, 12, 24

All 30 archived fits (two estimators, five horizons, three seeds) were included. Each evaluates all 200 held-out epidemics with 1,000 posterior draws; no regular-only filtering. Every run has 200 valid cases and zero reported nonfinite rate. RMSE, CRPS and coverage independently reaggregated from per-epidemic caches agree with the saved summaries within 2.4e-16. KS values are reused from saved summaries, not reconstructed from unavailable ranks.

`accuracy_mean_sample_sd.csv` reports the arithmetic mean and sample SD (ddof=1) across training seeds 0,1,2. This SD describes training variability, not a confidence interval for test-set performance. `condition_counts.csv` explicitly records simulator condition counts without exclusions.

At T=500, log(1+I) RMSE is 1.0375±0.2027 for BayesFlow and 0.1609±0.0024 for CFM. CFM's corresponding pooled KS distance is 0.2099±0.0738 and 90% coverage is 0.8764±0.0224. Better point accuracy does not establish full calibration. Correlated days and discrete infection ties limit the pooled KS interpretation.

This is a separate **flat-mean** training profile, not the principal smooth-mean baseline. T=308 replaces the erroneous label 300. `provenance.json` records every checkpoint hash, evaluation settings and original hardware. Training and inference timing CSVs retain their original GPU provenance (NVIDIA GeForce RTX 2080 Ti); they are not local CPU benchmark estimates. No new fitting, MCMC or neural sampling was performed.

Reproduce:

```sh
PYTHONPATH=src python scripts/report_saved_horizons.py --source-root /path/to/original/repository
```

Comment 15 is addressed by the complete appendix table and accuracy figure. Comments 8/12/24 are addressed for these changed artifacts, their available timing records and this reproduction recipe. Other applications are outside this PR.
