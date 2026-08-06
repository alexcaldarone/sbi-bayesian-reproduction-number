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

Every reported result has a numbered executable recipe under `experiments/`,
resolved settings, declared model dependencies, and exact filenames in
`experiments/manifest.yaml`.

```bash
# Tiny end-to-end runs with real optimization, checkpoint reloads and posterior draws
uv run python experiments/run_all.py --smoke

# Run full simulation, training, evaluation, summary and rendering workflows
uv run python experiments/run_all.py
```

Experiments 01, 05, 07, and 08 contain explicit `train` stages because they own
distinct models. Experiments 02, 03, 04, 06, and 09 deliberately reuse the
Experiment 01 checkpoints and therefore expose no fake training stage. Each local
README names the checkpoint source and command. The old compact paper caches may
remain in Git for historical comparison, but active experiment code never reads
them.

Full checkpoints and MCMC chains are generated under ignored `outputs/`
directories and are intentionally not committed. The expensive matched R MCMC is
a separate stage or Slurm array so neural workflows remain inspectable without an
R runtime. Reusable single-model commands are documented in `scripts/README.md`.

## Development

```bash
uv run pytest
uv run pyright src
bash -n scripts/simulate.sh experiments/*/run_slurm.sh
```

The test suite covers the simulator, both supported neural constructions, AR(1) scalar targets, metadata compatibility, legacy loading, metrics, MCMC formulas and all experiment smoke workflows.

## License

The project code is MIT-licensed; see `LICENSE`.
