# 08 — AR(1) parameter sensitivity

This experiment simulates from the declared uniform phi and log-uniform sigma
priors. It trains both supported posterior families for three targets: inferred
sigma, inferred phi, and jointly inferred phi/sigma.

- BayesFlow uses the fixed paper horizon `T=100` and a CNN–LSTM summary with a
  MAF posterior.
- CFM uses the source experiment's
  `T ~ DiscreteUniform(60, 180)` training distribution. It transports one global
  token for each inferred AR(1) parameter jointly with the `[L, log1p(I)]`
  trajectory tokens. Bounded parameters are mapped to real-valued coordinates:
  scaled-logit phi and scaled-logit log-sigma.

Both methods are evaluated on the same independently simulated `T=100` cases.
CFM is additionally evaluated on held-out variable-length epidemics from the
same `T=60,...,180` distribution, with scalar recovery stratified into 30-day
length bins.
The method-specific figures are prefixed with `bayesflow_` or `cfm_`. The three
existing unprefixed paper outputs remain aliases of the BayesFlow figures; the
new CFM diagnostics are therefore added without silently changing old outputs.

```bash
uv run python experiments/08_ar1_parameter_sensitivity/run.py all
uv run python experiments/08_ar1_parameter_sensitivity/run.py all --smoke
```

Experiment 01 supplies the fixed-parameter BayesFlow and CFM checkpoints used
as the comparison curves. After Experiment 04's separate MCMC job and
`summarize` stage have completed, rerun this experiment's `render` stage to add
the green Swiss reference. The three unprefixed
PDFs retain the paper's BayesFlow comparison; additional CFM versions keep an
explicit `cfm_` prefix.

Stages: `prepare`, `train`, `evaluate`, `summarize`, `render`, `all`.

The complete model definitions, optimizer settings, simulation ranges, seeds,
posterior sample count, and ODE step count are declared in `config.yaml`. The
`train()` function in `run.py` contains both training paths and writes six
metadata-backed checkpoints under `outputs/checkpoints/`. CFM rejection effort
and residual degenerate-path rates are recorded with the training and evaluation
outputs.
