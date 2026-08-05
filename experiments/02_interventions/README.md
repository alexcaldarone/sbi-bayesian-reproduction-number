# 02 — Intervention settings

Rebuilds Table `intervention-results` and the O4 method-comparison figure for scenarios O1–O8. MCMC convergence gates remain enabled for paper summaries.

```bash
uv run python experiments/02_interventions/run.py all
uv run python experiments/02_interventions/run.py all --smoke
```

Run the prepared MCMC manifest with `scripts/run_mcmc_reference.R`; completed non-converged fits are retained for audit but excluded from summaries.
