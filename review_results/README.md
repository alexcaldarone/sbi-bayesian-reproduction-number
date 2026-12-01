# Review campaign: evidence and reproduction

The planned comparison includes 25 frozen baseline datasets and Switzerland.
Only the Swiss analysis resumed after the pilot. The representative baseline
failures keep the 25-case batch closed. The individual reports record which
inputs, model checkpoints and retained chains support each result.

| Change | Recipe | Compact evidence |
|---|---|---|
| Global target and input identity | `prepare_reference_campaign.py`, `validate_global_reference.R` | `inputs/`, `01_target_validation.*` |
| Resumable diagnostics and economical pilot | `run_validated_reference.R`, `run_reference_pilot.py` | `02_protocol.md`, `02_pilot/`, hardware/dependency/profile records |
| Cached baseline boundaries and training-record audit | `report_cached_baseline.py`, `audit_baseline_training_records.py` | `03_baseline/` |
| Gated reference expansion and matched metrics | `run_reference_baseline_batch.py`, `sample_campaign_neural.py`, `report_reference_baseline.py` | `03_baseline/README.md`; large draws outside Git |
| Fixed-parameter Swiss comparison | `run_validated_reference.R`, `sample_campaign_neural.py`, `report_matched_swiss.py` | [Swiss results and diagnostics](04_swiss/README.md) |
| Saved horizon accuracy | `report_saved_horizons.py` | `05_horizons/` |
| Saved joint-hyperparameter evidence | `report_saved_joint.py` | `06_joint/` |

All scripts are in `scripts/`. Each change has a
linked code/paper PR; see the paper repository's `revision_responses.md` for
numbered responses and unresolved limitations.

## Inputs and software

Use Python 3.12/3.13 with the repository environment and the R dependencies
pinned in `renv.lock`. The actual local run used R 4.5.2 and posterior 1.8.1;
`02_loaded_R_packages.json` records loaded package versions. Set `R_LIBS_USER`
if restored R dependencies reside outside the default library. The campaign
used an Apple M4 CPU and at most four cores, with one BLAS thread per process.
Old GPU training/inference timings retain their separate hardware provenance.

```sh
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/prepare_reference_campaign.py --source-root /path/to/archived-repository --output review_results/inputs
Rscript --vanilla scripts/validate_global_reference.R
python scripts/run_reference_pilot.py --output /path/to/new-pilot
python scripts/report_saved_horizons.py --source-root /path/to/archived-repository
python scripts/report_saved_joint.py --source-root /path/to/archived-repository
```

Inspect `--help` and the individual report READMEs for output arguments and
source registries. Input arrays and checkpoints are identified by hashes; the
input builder refuses to replace differing frozen contracts. Existing
checkpoint files and archived caches must be available at the recorded
relative paths under the supplied source root.

## Storage and qualification

Individual RDS chains, RNG states and raw neural draw archives stay outside
ordinary Git history. Compact archive indexes record their durable locations,
sizes and SHA256 checksums. `scripts/archive_reference_results.py` validates
completed archives against their final chain hashes, refuses to replace
different files, and copies compact evidence separately. Keep the complete
fit directory, including its
`config.rds`, to resume under an identical statistical configuration.

The case 99 pilot compares one, five and ten infection updates per L update.
Only qualifying settings are eligible; the best minimum effective-sample rate
must also qualify on cases 86/143 and Switzerland. Failure closes production
expansion, rather than triggering replacement cases or weaker diagnostics.
The new all-coordinate checks must not be equated with the older diagnostic
flags when discussing historical runs.
