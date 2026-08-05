# Paper experiments

The numbered directories are the authoritative map from paper results to code. `manifest.yaml` records every active table/figure label, its logical inputs and exact output filename; `cache_provenance.yaml` and `cache_checksums.sha256` describe the compact derived inputs retained in Git.

| Recipe | Paper result |
|---|---|
| `01_paired_recovery` | paired T=100 recovery and Table `paired-t100` |
| `02_interventions` | eight intervention settings |
| `03_count_misspecification` | Poisson to negative-binomial misspecification |
| `04_swiss_application` | fixed-period Swiss comparison |
| `05_long_period_rolling` | rolling long-period Swiss analysis |
| `06_runtime` | computational-cost table |
| `07_horizon_scaling` | T=100–500 scaling and long direct comparison |
| `08_ar1_parameter_sensitivity` | inferred phi/sigma appendix |
| `09_eu_application` | 30-country EU transfer appendix |

Run every checksummed cache-backed publication renderer with:

```bash
uv run python experiments/run_all.py
```

Run the complete tiny-data integration suite with:

```bash
uv run python experiments/run_all.py --smoke
```

Each local `run.py` exposes `prepare`, `train`, `evaluate`, `summarize`, `render`, and `all`. Default mode reconstructs the submission artifacts from committed compact caches and records the scientific rerun commands. Smoke mode generates fresh tiny data and checks the supported neural constructors, CFM loss, metrics, serialization, and plotting. Full checkpoints and MCMC chains use the logical IDs in `manifest.yaml`; their external publication URLs are intentionally deferred.
