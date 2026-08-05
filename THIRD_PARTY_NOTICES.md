# Third-party notices

## Matched MCMC reference

`third_party/BayesianReproductionNumber-negativebinomial/functions_MCMC_R.R` is derived from code by Hans Künsch and Fabio Sigrist and was vendored from commit `df3e15773904baa39587712f4808fac089461c4b` of `alexcaldarone/bayesian_reproduction_number_thesis`. Local changes add the negative-binomial observation option, AR(1) prior geometry, deterministic manifest execution and convergence/timing metadata. `SOURCE.md` in that directory records the copied files.

No explicit upstream license file was present when the code was vendored. The repository's MIT license therefore does **not** automatically relicense these R files. Redistribution or reuse of the vendored implementation should be cleared with its original authors; reviewers may execute it for reproduction of the submitted research. This notice should be replaced with an explicit upstream license grant before a general-purpose software release.

The R runner also uses `coda` and `jsonlite`; exact package versions are recorded in `renv.lock` and remain subject to their own licenses.
