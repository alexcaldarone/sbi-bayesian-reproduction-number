- When creating a new branch, ALWAYS base off of the latest commit on the main branch. Never branch off one of the other branches.

- When writing .sh scripts for Slurm, which are to be run with the `sbatch` command, DO NOT include the `--mem-per-gpu` flag as it gives an error on the server: `sbatch: fatal: --mem, --mem-per-cpu, and --mem-per-gpu are mutually exclusive`.