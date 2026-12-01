# Simulation-Based Inference for Reproduction Numbers

This repository is the reproducibility package for *Simulation-Based Inference for Self-Exciting Count Processes with Latent States*. It estimates the complete latent effective-reproduction-number path and infection path from daily detections.

The supported methodology is deliberately narrow:

- BayesFlow-style neural posterior estimation with a CNN–BiLSTM or Transformer summary network and MAF posterior;
- conditional flow matching for joint `(L, I)` inference;
- the matched AR(1) MCMC reference in R.

The removed autoregressive LI flows, `(L, tau²)` estimators and forecasting prototypes remain recoverable from Git ref `archive/pre-paper-cleanup` but are not part of the public API.

## Install

Python 3.12 and 3.13 are supported. The locked environment includes the CUDA
12 libraries used by the neural training runs on the cluster.

```bash
uv sync --frozen
uv run pytest
```

PyTorch uses CUDA automatically when a compatible NVIDIA GPU is available. The
smoke configurations explicitly use the CPU so that they can also be run on a
development machine.

The local MCMC runner requires R plus `coda` and `jsonlite`. Their paper versions
are recorded in `renv.lock`; install the packages locally with:

```bash
Rscript --vanilla -e \
  'install.packages(c("coda", "jsonlite"), repos="https://cloud.r-project.org")'
```

## Library API

```python
from sbi_bayesianreproductionnumber import EpidemicConfig, simulate_epidemics

config = EpidemicConfig(observation_length=100, phi=0.95, sigma=0.08)
batch = simulate_epidemics(config, n=8, seed=1)
```

Public objects include `EpidemicConfig`, `EpidemicBatch`, `BayesFlowEstimator`, `ConditionalFlowMatchingPosterior`, `PosteriorSamples`, `load_posterior`, and `evaluate_posterior`. New checkpoints require a versioned metadata sidecar; loaders reject mismatched observation geometry and simulator settings. Legacy paper `.pkl` checkpoints remain loadable because their original embedding module paths are retained.

## Reproduce the paper

The November 2026 review campaign has a separate [evidence and reproduction
index](review_results/README.md). It validates the corrected global reference,
requires pilot qualification before expanding to the frozen25 baseline cases,
and reuses saved horizon and joint-hyperparameter results. Historical MCMC
outputs are not automatically qualified references.

The original experiment suite has numbered executable recipes under
`experiments/`, with resolved settings and explicit output filenames. The
plain-language index in `experiments/README.md` maps that suite to its outputs;
the review-campaign index above identifies the revised paper artifacts.

```bash
# Tiny end-to-end runs with real optimization, checkpoint reloads and posterior draws
uv run python experiments/run_all.py --smoke

# Run the full neural workflows locally
uv run python experiments/run_all.py

# Submit the full neural workflows to Slurm in dependency order
bash experiments/submit_all_slurm.sh
```

On Euler the submitter can place the environment, package cache, and all
experiment outputs on `$SCRATCH`; it then schedules a final validation job for
the declared paper files. See the [cluster instructions](experiments/README.md)
for the three environment variables and the validation command.

Experiments 01, 05, 07, and 08 contain explicit `train` stages because they own
distinct models. Experiments 02, 03, 04, 06, and 09 deliberately reuse the
Experiment 01 checkpoints and therefore expose no fake training stage. Each local
README names the checkpoint source and command.

The commands above never launch MCMC. Each affected experiment has a small,
local `run_mcmc.py` that reads its prepared experiment data. The affected
summary and render stages are then rerun. The exact commands are in
the [local MCMC section](experiments/README.md#local-mcmc). Full checkpoints and
MCMC chains are generated under ignored `outputs/` directories and are
intentionally not committed.
Reusable single-model commands are documented in `scripts/README.md`.

## Development

```bash
uv run pytest
uv run pyright src
bash -n scripts/simulate.sh experiments/*/run_slurm.sh
```

The test suite covers the simulator, both supported neural constructions, AR(1) scalar targets, metadata compatibility, legacy loading, metrics, MCMC formulas and all experiment smoke workflows.

## License

The project code is MIT-licensed; see `LICENSE`.
