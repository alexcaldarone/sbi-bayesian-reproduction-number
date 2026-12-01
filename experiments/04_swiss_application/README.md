# 04 — Fixed-period Swiss application

## Revised paper: existing-checkpoint campaign

The revised paper uses the frozen manifest in `review_results/inputs/swiss`,
the three archived baseline checkpoints, and `scripts/report_matched_swiss.py`.
No training is required. From the repository root:

```sh
PYTHONPATH=src python scripts/sample_campaign_neural.py --source-root /path/to/archived-repository --output /path/to/neural --datasets swiss
PYTHONPATH=src python scripts/report_matched_swiss.py --neural-root /path/to/neural --reference /path/to/qualified-swiss-fit
```

The Swiss reference is obtained or resumed through the documented global
pilot, with four chains, 2,000 warm-up iterations, 5,000-retained blocks,
all-coordinate Rhat<1.01 and bulk/tail ESS>=400. The current selected candidate
uses five global infection updates per L update. A fit directory must pass
its own diagnostics; do not pass a simulated fit, an averaged summary or an
unqualified Swiss fit. If no reference qualifies, omit `--reference`: the
report explicitly records that agreement and MCMC widths are unavailable.

All methods receive the same once-rounded STL array for 31 August–8 December
2020 (T=100), with infection initialization300 and identical exported kernels.
The report produces two shared panels, corrected dates, all-retained pooled
MCMC quantiles when available, interval widths and agreement metrics. It does
not use the four-panel files below. See `review_results/04_swiss` for results
and `review_results/README.md` for provenance and archive handling.

## Separate fresh-training recipe

The numbered `run.py` workflow remains available for models newly trained by
Experiment01. It is a separate checkpoint profile from the archived-checkpoint
review campaign and retains four legacy-layout output panels for compatibility.
It is not a shortcut for reproducing the revised paper's recorded results.

```sh
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/04_swiss_application/run.py all
uv run python experiments/04_swiss_application/run_mcmc.py
uv run python experiments/04_swiss_application/run.py summarize
uv run python experiments/04_swiss_application/run.py render
```

`prepare` applies nonnegative rounding once, before either neural or MCMC
inference. `evaluate` records the actual observations, observation start and
checkpoint hash with every posterior. The separate local `run_mcmc.py`
validates those integer observations, exports a shared Python-kernel contract,
and invokes `run_validated_reference.R`. It never silently rounds different
inputs for R. `summarize` rejects unmatched neural inputs, incorrect dates,
unqualified or non-Swiss reference metadata, changed contracts and incomplete
latent coordinates. Old unverified posterior archives must be regenerated;
they are not silently relabelled.

Stages: `prepare`, `evaluate`, `summarize`, `render`, `all`. MCMC remains a
separate local operation and is not launched by the neural `all` stage.
The four legacy-layout panels use the corrected 28-day pre-observation offset
and gray dashed reference lines. The revised paper uses the two-panel report
at the top of this page.
