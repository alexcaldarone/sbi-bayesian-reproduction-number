# Baseline and boundary evidence

The frozen 25-case subset is kept separate from the original 200-case neural evaluation. This analysis uses the saved 2,000-draw per-case/day metric caches and requires no new posterior sampling. It reproduces 36 cached full-cohort estimates, including KS distances, to at most 1.2e-16. It does not replace older published estimates from different neural draws without identifying that change.

All 127 latent days, the final 14 days, and the preceding 113 days are reported for L and log(1+I): RMSE, CRPS, 90%/95% coverage and widths, and pooled KS distance. Uncertainty uses 2,000 bootstrap resamples of whole epidemics (seed20261129). The stored strict ranks use (rank+0.5)/2001; discrete ties are not randomized. Their multiplicities are unavailable, so no tie-corrected SBC claim or iid KS p-value is made.

Across all 200 epidemics, final-14-day L coverage is 90.14% (BayesFlow), 90.29% (Transformer) and 90.18% (CFM). Corresponding log-infection coverage is 91.39%, 93.36% and 92.54%. All methods have wider intervals and larger point errors near the boundary. These results support appropriate average end-window widening under this simulator, not universal calibration for real data or agreement with a qualified reference.

The existing dataset has 0.528% zero infection counts, 2.0% infection counts below five, and 12/200 epidemics with at least one zero infection. Two epidemics (IDs36,137) have all final 12 infection counts zero and are extinct under the closed renewal model. Detection zeros account for 0.46% of observed days. No cases were removed from this audit.

Thirty archived horizon training records were inspected: all 15 CFM histories contain finite losses; all 15 BayesFlow histories are empty. These are a different training profile, not recovered baseline histories. Main-baseline loss histories and pre-clipping infection outputs are not supplied by the metric caches. Empirical finiteness does not settle the theoretical concern about continuous density estimation for discrete infection counts; dequantization remains deferred.

The separate neural sampler saves raw log-infection outputs as well as transformed infections, records clipping frequency, and measures CPU inference time from the same canonical inputs. Its checkpoint-loading smoke check passed for all three existing estimators. These smoke draws are not used as scientific results.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/report_cached_baseline.py --source-root /path/to/original/repository
PYTHONPATH=src python scripts/sample_campaign_neural.py --source-root /path/to/original/repository --output /path/to/new-draws --datasets baseline_086 swiss
```

Comment16's simulation boundary component is addressed by the full-cohort analysis. Comment4 is addressed empirically with explicit missing-output/theoretical limitations. Comments11/13 and reference-agreement metrics remain conditional on the pilot and new matched runs; a cache-only report cannot supply MCMC results or matched CPU costs.

## Gated reference expansion and matched analysis

`run_reference_baseline_batch.py` refuses to expand unless the pilot summary
qualifies the selected setting on case99, cases86/143 and Switzerland. It
reuses qualifying pilot chains, records failures for the frozen25 cohort and
never substitutes cases. Each production dataset uses four parallel chains
and the same 100,000-retained/chain or two-hour limit.

```sh
PYTHONPATH=src python scripts/run_reference_baseline_batch.py --pilot /path/to/pilot/pilot_summary.json --output /path/to/baseline
PYTHONPATH=src python scripts/sample_campaign_neural.py --source-root /path/to/archive --output /path/to/neural --datasets baseline_007 baseline_016
PYTHONPATH=src python scripts/report_reference_baseline.py --source-root /path/to/archive --batch /path/to/baseline/batch_summary.json --neural-root /path/to/neural
```

The neural sampling command accepts all frozen dataset IDs (the two above
illustrate its arguments). Existing valid outputs are checksummed and reused.
The matched analysis keeps missing and failed cases visible. It supplies no
full-cohort MCMC metric unless all25 cases qualify; any qualified-case-only
aggregate is separately labelled. All-retained MCMC quantiles define medians
and intervals; a reproducible 2,000-draw export defines CRPS and descriptive
rank/sample distances. Whole-epidemic bootstrap intervals preserve dependence
between days but do not measure finite-chain Monte Carlo error. Strict ranks
retain discrete ties and MCMC dependence; iid KS p-values are not reported.

`matched_agreement.csv` aggregates RMS posterior-median differences, mean
90% interval intersection-over-union, Wasserstein1 distances and descriptive
two-sample KS distances on the same explicitly labelled cohorts. The
corresponding per-case values remain available for inspection.

`archived_training_audit.json` separately inventories sidecars for the three
actual baseline checkpoints and three same-date candidate TensorBoard logs.
No checkpoint-side training duration, hardware or loss history is recorded.
The candidate logs have no verified link to these checkpoint hashes; their
short histories are not substituted for the missing baseline records. This
is distinct from the attributable horizon histories audited above.

```sh
python scripts/audit_baseline_training_records.py --source-root /path/to/archive
```
