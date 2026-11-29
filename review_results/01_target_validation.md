# Global reference target validation

The old global Poisson proposal excluded zero infections, its initializer did not enforce detection totals, and independently discretized R kernels could differ from the simulator. The reference now exports Python inputs, proposes valid detection allocations, retains zero states and evaluates the capped renewal target in both updates. Block updates and negative-binomial sampling are outside this change.

Independent augmented-density checks: 309 finite ratios agreed to 3.0e-15; 291 impossible proposals were rejected. On an enumerable zero-detection posterior, 12,000 retained draws recovered four exact expectations within one Monte Carlo standard error. The truncation probability bound is 6.1e-24. These checks establish implementation consistency, not production mixing.

Ten Python/R tests passed: prior precision, Poisson parameterization, zero-series handling, runner smoke test, frozen selection/calendar, input validation and an independent capped L acceptance ratio. The report JSON records source hashes and R version. The paper compiles with latexmk.

## Reproduction

```sh
PYTHONPATH=src python scripts/prepare_reference_campaign.py --source-root /path/to/original/repository --output /path/to/frozen-inputs
Rscript --vanilla scripts/validate_global_reference.R . review_results/01_target_validation.json
PYTHONPATH=src python -m pytest tests/evaluation/test_mcmc_r.py tests/evaluation/test_reference_contract.py
```

`inputs/campaign.json` freezes the 25 zero-based IDs drawn without replacement (NumPy default_rng, seed 20261129) and the Swiss input. Each dataset manifest records actual arrays, hashes, checkpoints, model settings and dates. Swiss observations span 31 August–8 December 2020; latent dates span 3 August–7 December. The final 14 latent days start on 24 November. All neural and reference evaluations must consume these inputs.

## Responses to supervisor comments

- **7:** the historical Swiss table is not a Swiss posterior and must be replaced after diagnostic qualification; unresolved here.
- **14:** target implementation and numerical safeguards documented; production diagnostics and stopping rules belong to PR 2.
- **16:** canonical Swiss dates and inputs fixed; interval widths and boundary comparisons still require results.
- **22:** common input/model contract established for this campaign; other applications remain unvalidated.
- **11/13:** baseline accuracy and runtime results remain pending. No production results are claimed by this validation.

Historical positive-count or unmatched-kernel global outputs are superseded for this campaign. Misspecification-dominance claims are softened because the required matched comparisons are deferred.

CI portability: historical checkpoint paths live in `reference_checkpoint_registry.json`, preserving the repository's rule that executable recipes do not hard-code archived run names. R-dependent tests follow the existing skip policy when Rscript is unavailable; they were executed successfully locally. An explicit invariant assertion in CFM's joint-global update resolves a pre-existing optional-value type-check error without changing valid sampling behavior.
