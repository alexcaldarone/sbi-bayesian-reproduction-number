# 04 — Fixed-period Swiss application

`prepare` loads and smooths the declared Swiss dates from `data/raw/`.
`evaluate` draws from the three Experiment 01 posteriors. The neural networks are
not fitted to Swiss observations. The optional `mcmc` stage directly invokes the
vendored matched AR(1) reference.

```bash
uv run python experiments/01_paired_recovery/run.py all
uv run python experiments/04_swiss_application/run.py all
uv run python experiments/04_swiss_application/run.py mcmc
uv run python experiments/04_swiss_application/run.py summarize
uv run python experiments/04_swiss_application/run.py render
```

Stages: `prepare`, `evaluate`, `mcmc`, `summarize`, `render`, `all`.

The local `plot.py` writes the four square panels included by the manuscript.
Run `mcmc`, then `summarize` and `render` again, to reproduce the MCMC bands.
