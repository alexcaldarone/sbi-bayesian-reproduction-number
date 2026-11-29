# Global-reference pilot protocol

Run `scripts/run_validated_reference.R`, rather than the historical runner, for the new campaign. It accepts only the frozen Poisson/AR(1) manifest, uses global infection updates, stores each complete chain and RNG state, and separately records completion and diagnostic qualification. The target is unchanged from PR 1.

## Decisions

- Four chains and at most four CPU cores; BLAS threads per process are one. The local host is an Apple M4 with 32 GiB RAM. Original GPU timings are not substituted for local timings.
- Warm-up 2,000; retained blocks 5,000; strict rank-normalized split Rhat<1.01 and both bulk/tail ESS>=400 for **all** reported L and log1p(I) coordinates.
- Only model-proven zero infection coordinates are exempt. Constant traces alone fail. A restart test reproduces the uninterrupted draws and RNG state exactly.
- Initialization, warm-up, sampling, checkpointing and diagnostics are included in elapsed cost; the final export of derived posterior summaries is excluded. No proportional warm-up timing estimate is presented as a measured phase time.
- Individual chain archives remain outside ordinary Git; compact metadata, diagnostics, checksums and reports are committed. Successful-fit quantiles use all retained draws; a reproducibly selected 2,000-draw export supports matched neural metric calculations.
- The case-99 configurations use infection-update ratios 1,5,10. Selection requires diagnostic qualification and maximizes minimum bulk/tail ESS per elapsed second. Cases86,143 and Switzerland validate the selected ratio. No easier replacement cases or relaxed thresholds.
- The pilot campaign has eight elapsed hours. Each candidate fit has 100,000 retained draws/chain or two hours. The whole pilot controls production expansion. Failed attempts remain visible.
- Fixed AR(1) prior quantities are cached. The short profile in 02_profile.csv used 120 iterations on case99, includes R compilation/start-up effects and points to the infection update as the principal cost; it is not a production runtime estimate. Larger sampler rewrites are out of scope.

## Reproduction

Restore the pinned R dependencies in renv.lock into an R library visible to `Rscript --vanilla` (for example via R_LIBS_USER). Set the same variable for the pilot and tests.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
Rscript --vanilla scripts/run_validated_reference.R --manifest review_results/inputs/baseline_099/manifest.json --output-dir /path/to/chains/case99-boost1 --boost-i 1
python scripts/run_reference_pilot.py --output /path/to/pilot
PYTHONPATH=src python -m pytest tests/evaluation/test_reference_protocol.py
```

Reinvoking the same configuration resumes its saved chains; input/model/protocol changes are rejected. Explicitly changed stopping limits may extend the same experiment. The runner checks the wall-time deadline between iterations, so a final in-flight iteration and final diagnostics/serialization can slightly exceed it; no additional sampling block is launched after the limit.

## Comment response

Comment14 is addressed by the settings, stopping rules, exact continuation, diagnostics and published pilot results once available. Comments11/13/16/22 depend on downstream qualified fits; this protocol alone does not resolve their empirical parts. Neither a completed.flag file nor a successful process exit means the fit passed diagnostics.

The historical runner retains an uncapped default for negative-binomial configurations and rejects an explicitly capped negative-binomial target. The cap correction is validated only for the Poisson campaign; deferred count-model applications are not silently changed.
