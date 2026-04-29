# SVI + SBI for Latent Count Processes

This repository is organized around script-driven experiments for validating a
hybrid inference strategy:

- simulation-based inference (SBI) for low-dimensional parameters
- structured variational inference (SVI) for high-dimensional latent paths

The main target is the self-exciting epidemic model with delayed detections from
Kunsch and Sigrist, using a relaxed augmented multinomial variational model with
explicit delay allocations. Simpler count-state models are included to isolate
failure modes before running the full epidemic benchmark.

## Quick Smoke Run

```bash
python scripts/run_experiment.py --config configs/debug_smoke.yaml
```

Each run writes outputs under `results/<experiment>/<run_id>/`.

## Main Scripts

- `scripts/generate_data.py`: simulate train/validation/test datasets
- `scripts/train_sbi.py`: train `q(theta | y)` with neural posterior estimation
- `scripts/train_svi.py`: train `q(latents | y, theta)` with a relaxed ELBO
- `scripts/run_joint_inference.py`: combine SBI and SVI posterior samples
- `scripts/run_coverage.py`: compute calibration, coverage, and predictive checks
- `scripts/compare_methods.py`: compare inference outputs across methods
- `scripts/run_epidemic_reference_mcmc.R`: run the vendored R reference MCMC

The original exploratory notebooks and previous code were archived in
`_archive/pre_rewrite/`. The protected files named by the project owner were
left untouched.
