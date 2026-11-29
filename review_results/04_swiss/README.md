# Matched fixed-parameter Swiss comparison

The comparison uses the frozen Swiss input contract, three existing baseline
checkpoints and, only when qualified, the genuine Swiss global-reference fit.
Observation dates are 31 August–8 December 2020 (100 days); latent dates are
3 August–7 December (127 days). Reproduction-number comparisons use 31 August–
7 December (99 days). The final 14 latent days are 24 November–7 December.
All methods receive identical once-rounded Python STL detections and share
phi=.95, sigma=.08, the smooth prior mean, infection initialization 300,
Python-exported kernels and the 1e7 numerical renewal-intensity cap.

`scripts/report_matched_swiss.py` requires 2,000 draws from each neural method,
validates checkpoint/input hashes, and refuses an unqualified or non-Swiss
reference. Reference medians and intervals come from all pooled retained
chain draws. Agreement consists of RMS/absolute posterior-median differences
and mean central 90% interval intersection-over-union. Widths are reported at
90% and 95%, over the full comparison window, its final 14 days and preceding
days. None of these quantities measures accuracy against real-data truth.

The report produces two shared panels with consistent method order, sentence
case and thin gray dashed MCMC curves beneath the neural curves. Historical
simulated-replicate summaries are not accepted. When no Swiss fit qualifies,
reference agreement and MCMC widths remain explicitly unavailable.

## Recipe validation

The older fresh-training Experiment 04 workflow also required corrections:
canonical rounding now happens before both neural and R inference; its
infection initialization is 300 to match Experiment 01; R receives exported
Python kernels and the validated global protocol; and its latent calendar
starts 28 days before the first observation. Its summarizer rejects mismatched
neural observations/dates, unqualified or simulated reference metadata,
changed input contracts and incomplete latent coordinates. Its separate
compatibility panels are not the revised paper's two-panel artifact.

Five targeted checks passed: shared canonical rounding, rejection of
mismatched neural preprocessing, rejection of unqualified/simulated reference
metadata, the separate local MCMC entry point, and the existing recipe
portability rules. Exact command:

```sh
PYTHONPATH=src python -m pytest tests/evaluation/test_swiss_contract.py tests/test_experiment_recipes.py::test_mcmc_is_separate_and_experiment_local tests/test_experiment_recipes.py::test_active_tree_has_no_removed_method_or_timestamped_recipe
```

Swiss posterior sampling and numerical results are pending the running pilot
and the queued existing-checkpoint inference; code validation alone does not
resolve comments 7/16/19/22.
