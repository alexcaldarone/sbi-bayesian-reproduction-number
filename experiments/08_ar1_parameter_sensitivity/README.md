# 08 — AR(1) parameter sensitivity

This experiment simulates from the declared phi and log-uniform sigma priors and
fits three distinct MAF posteriors: inferred sigma, inferred phi, and jointly
inferred phi/sigma. The scalar targets are appended after `[L, log1p(I)]`; sigma
is represented as `log(sigma)` inside the flow and transformed back by the loader.

```bash
uv run python experiments/08_ar1_parameter_sensitivity/run.py all
uv run python experiments/08_ar1_parameter_sensitivity/run.py all --smoke
```

Stages: `prepare`, `train`, `evaluate`, `summarize`, `render`, `all`.
