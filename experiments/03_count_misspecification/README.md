# 03 — Count misspecification

Rebuilds Table `misspecification-results` and the gamma 100/10 figures using paired latent paths. Oracle MCMC remains in diagnostics and is omitted from publication curves.

```bash
uv run python experiments/03_count_misspecification/run.py all
uv run python experiments/03_count_misspecification/run.py all --smoke
```
