# Saved results

[Reproduce the paper](../../README.md#reproduce-the-paper) from these files without training models or running chains. The script checks [file hashes](sha256.json), rebuilds the tables and figures, and compares the table values with [the printed numbers](../printed.json).

| Study | Main inputs |
|---|---|
| Baseline, interventions and count misspecification | `baseline.npz`, `examples.npz`, `shifts.csv.gz`, `shift_examples.csv.gz` |
| Switzerland, 100 days | `swiss_neural.csv`, `swiss_mcmc.csv` |
| Switzerland, 308 days | `direct_*.csv`, `rolling_*.csv`, `sequential.csv` |
| EU/EEA | `europe.npz` |
| Joint inference | `joint_scores.npz`, `swiss_joint.npz` |
| Accuracy and runtime across horizons | `horizons.csv.gz`, `horizon_ranks.npz`, `training_scaling.csv`, `inference_timings.csv` |

This folder excludes full chains, training datasets and weights. Fresh runs can differ from the saved results. [Checkpoint records](checkpoints.json) identify the available model hashes and hardware. One CFM timing run used a TITAN RTX instead of an RTX 2080 Ti.

The results include fits with poor mixing. See the [baseline](baseline_diagnostics.csv), [misspecification](shift_diagnostics.csv.gz), [Swiss](swiss_diagnostics.csv) and [Figure 3 and EU/EEA](figure_diagnostics.csv) diagnostics.

## Optional comparison with the manuscript

After rebuilding into a clean `outputs/paper/`, run this from the repository root with Poppler’s `pdftoppm` and a matching paper checkout (tested at `8d00cd7`).

```bash
python3 experiments/compare_paper.py /path/to/sbi-bayesian-reproduction-number-paper
```

This checks the printed values against the LaTeX tables and compares all 11 figure pages at 128 dpi. Fonts and plotting software can affect the pixel comparison.
