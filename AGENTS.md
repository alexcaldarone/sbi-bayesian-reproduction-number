- When creating a new branch, ALWAYS base off of the latest commit on the main branch. Never branch off one of the other branches.

- When writing a simulation script in Python in the `scripts/` directory, always create the corresponding `-sh` file to submit the simulation to Slurm.

- When writing .sh scripts for Slurm, which are to be run with the `sbatch` command, DO NOT include the `--mem-per-gpu` flag as it gives an error on the server: `sbatch: fatal: --mem, --mem-per-cpu, and --mem-per-gpu are mutually exclusive`.

- ALWAYS test a training/experiment script end-to-end on a few generated data points (e.g. `--smoke`, or a tiny `--n-sims`) BEFORE committing it. These scripts run for hours on the cluster, so an error that only surfaces late (e.g. at the plotting step) wastes a full run. When committing a change that spans multiple files (e.g. a function signature and its caller), `git add` ALL of them together and verify with `git status`/`git diff --cached` that nothing is left behind — a partial commit caused a `plot_main()` signature mismatch that killed a batch of runs.

- Use the skills in the `.claude/` folder at the root of this repository.

- When creating a new branch and pushing, use the naming convention `feat/...`, `fix/...`, `docs/...` or similar based on what you are doing. Do not start a branch name with `codex/`.