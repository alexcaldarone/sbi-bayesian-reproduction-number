# Data sources and artifact policy

## Swiss detections

The fixed and rolling Swiss analyses use `data/raw/COVID19Cases_geoRegion_July14.csv`. Rows with `geoRegion == CH` are selected by ISO date; preprocessing removes the weekday component with the paper's STL procedure and records the selected calendar window and resulting `lam0` in experiment metadata. The repository does not claim ownership of the source surveillance data; users must follow the source provider's terms.

## EU detections

The EU transfer appendix uses the country-level input retained as `data/raw/eu_data.csv`. Its 30-country selection, date window and preprocessing settings are resolved in `experiments/09_eu_application/config.yaml` and the corresponding derived-cache metadata.

## Simulated data

All simulated datasets are generated from resolved experiment YAML with local NumPy random generators. Every NPZ dataset has an adjacent JSON sidecar containing simulator geometry, observation law, seed and schema version.

## Large artifacts

Full checkpoints, posterior arrays, MCMC chains and cluster intermediates are ignored. `experiments/manifest.yaml` maps logical artifact IDs to filenames, provenance, checksums and optional future URLs. The current release defers the external upload; no timestamped local path is part of a recipe.
