# Simulation-Based Inference for Reproduction Numbers

This repository is the reproducibility package for *Simulation-Based Inference for Self-Exciting Count Processes with Latent States*. It estimates the complete latent effective-reproduction-number path and infection path from daily detections.

The supported methodology is deliberately narrow:

- BayesFlow-style neural posterior estimation with a CNN–BiLSTM or Transformer summary network and MAF posterior;
- conditional flow matching for joint `(L, I)` inference;
- the matched AR(1) MCMC reference in R.

The removed autoregressive LI flows, `(L, tau²)` estimators and forecasting prototypes remain recoverable from Git ref `archive/pre-paper-cleanup` but are not part of the public API.

## Install

Python 3.12 and 3.13 are supported. The default environment is CPU-compatible and does not install NVIDIA packages directly.

```bash
uv sync --frozen
uv run pytest
```

For a CUDA cluster, install a CUDA-compatible PyTorch build following the cluster's module/toolkit policy, then run `uv sync`. Do not add `nvidia-*` wheels to this project's direct dependencies.

R reference runs use the versions recorded in `renv.lock`:

```bash
Rscript -e 'install.packages("renv"); renv::restore()'
```

## Library API

```python
from sbi_bayesianreproductionnumber import EpidemicConfig, simulate_epidemics

config = EpidemicConfig(observation_length=100, phi=0.95, sigma=0.08)
batch = simulate_epidemics(config, n=8, seed=1)
```

Public objects include `EpidemicConfig`, `EpidemicBatch`, `BayesFlowEstimator`, `ConditionalFlowMatchingPosterior`, `PosteriorSamples`, `load_posterior`, and `evaluate_posterior`. New checkpoints require a versioned metadata sidecar; loaders reject mismatched observation geometry and simulator settings. Legacy paper `.pkl` checkpoints remain loadable because their original embedding module paths are retained.

## Reproduce the paper

Every reported result has a numbered recipe under `experiments/`, resolved settings, logical artifact IDs and exact filenames in `experiments/manifest.yaml`.

```bash
# Fast end-to-end orchestration, simulation, model-forward, metrics and plotting checks
uv run python experiments/run_all.py --smoke

# Rebuild every reported table and figure from the checksummed compact caches
uv run python experiments/run_all.py
```

Each recipe also exposes `prepare`, `train`, `evaluate`, `summarize`, and `render` stages. In the default cache-backed mode these stages validate provenance, record the full scientific rerun commands, copy the frozen numeric tables and render the publication artifacts. `--smoke` instead generates tiny fresh data and exercises model construction, CFM loss evaluation, metrics, serialization and plotting end to end.

Full neural checkpoints and MCMC chains are intentionally not committed. The exact commands and logical inputs for a scientific rerun are recorded in each resolved `config.yaml`; `scripts/fetch_artifacts.py` is ready for a later DOI/URL-backed release. Compact result caches are covered by `experiments/cache_checksums.sha256` and their origins are recorded in `experiments/cache_provenance.yaml`.

Reusable commands are documented in `scripts/README.md`. Data provenance is in `DATA_SOURCES.md`; third-party MCMC provenance and licensing notes are in `THIRD_PARTY_NOTICES.md`.

## Development

```bash
uv run pytest
uv run pyright src
bash -n scripts/simulate.sh experiments/*/run_slurm.sh
```

The test suite covers the simulator, both supported neural constructions, AR(1) scalar targets, metadata compatibility, legacy loading, metrics, MCMC formulas and all experiment smoke workflows.

## Citation and license

Citation metadata is provided in `CITATION.cff`. Original project code is MIT-licensed; the vendored MCMC files have separate attribution and licensing status described in `THIRD_PARTY_NOTICES.md`.
