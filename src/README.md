# How the code fits together

The [numbered experiments](../experiments/) run each study. This directory contains the code they share.

## From detections to estimates

In the [baseline study](../experiments/01_paired_recovery/), the simulator generates epidemics with known reproduction numbers, infections and detections. BayesFlow and conditional flow matching (CFM) learn to draw reproduction number and infection trajectories given detections. A trained model can be reused for new series.

For each held-out epidemic, `run.py` passes its detections to the trained models. Separately, `run_mcmc.py` sends the same detections and model settings to R. Neither method uses the other’s estimates.

The `summarize` step scores both against the simulated truth. For real data, the comparison measures agreement between methods. The `render` step plots their estimates together.

## Shared code

| Folder | Role |
|---|---|
| [sbi_bayesianreproductionnumber/](sbi_bayesianreproductionnumber/) | Simulates epidemics, trains neural estimators and runs inference. |
| [R/](R/) | Runs MCMC for the comparisons. |
| [paper_metrics/](paper_metrics/) | Computes accuracy, coverage, agreement and runtime summaries. |
| [paper_figures/](paper_figures/) | Draws the same plots from saved or newly computed results. |

## Inside `sbi_bayesianreproductionnumber`

| Folder | Role |
|---|---|
| [simulator/](sbi_bayesianreproductionnumber/simulator/) | Generates latent trajectories and delayed detections. Also reads and preprocesses real case counts. |
| [models/](sbi_bayesianreproductionnumber/models/) | Defines the neural estimators. |
| [models/estimators/](sbi_bayesianreproductionnumber/models/estimators/) | Fits the BayesFlow joint posterior for reproduction numbers and infections. |
| [models/sbi/](sbi_bayesianreproductionnumber/models/sbi/) | Implements the CNN–LSTM and Transformer networks and the CFM model. |
| [training/](sbi_bayesianreproductionnumber/training/) | Prepares training examples and fits the networks. |
| [evaluation/](sbi_bayesianreproductionnumber/evaluation/) | Runs held-out and rolling-window evaluations, sends checked inputs to R and collects results. |

Start with [simulation.py](sbi_bayesianreproductionnumber/simulation.py) to generate data or [posterior.py](sbi_bayesianreproductionnumber/posterior.py) to load a trained model and draw samples. [types.py](sbi_bayesianreproductionnumber/types.py) defines the data structures and [datasets.py](sbi_bayesianreproductionnumber/datasets.py) saves and loads simulated datasets.
