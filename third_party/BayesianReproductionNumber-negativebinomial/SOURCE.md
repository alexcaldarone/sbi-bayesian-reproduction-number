# BayesianReproductionNumber Negative-Binomial Reference Code

Vendored for portable comparison runs on VMs.

- Source path during vendoring: `../BayesianReproductionNumber-negativebinomial`
- Remote: `git@github.com:alexcaldarone/bayesian_reproduction_number_thesis.git`
- Source commit: `df3e15773904baa39587712f4808fac089461c4b`
- Files copied:
  - `functions_MCMC_R.R`
  - `code_Huisman_et_al.R`

The experiment wrapper calls the Poisson model path via
`f.MCMC(..., obs_model = "poisson")`.

