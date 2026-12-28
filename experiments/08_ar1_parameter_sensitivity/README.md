# Joint AR(1) inference

BayesFlow and CFM estimate persistence and innovation scale alongside reproduction numbers and infections. Table 8 evaluates recovery on 200 simulated epidemics. Figure 8 shows the Swiss trajectories and joint posterior.

After [setup](../README.md#setup), run from the repository root. This experiment trains its own models and needs only Python.

```bash
uv run python experiments/08_ar1_parameter_sensitivity/run.py all
```

In `outputs/`, open `ar1_parameter_recovery.csv`, `joint_trajectories_revised.pdf` and `joint_phi_sigma_revised.pdf`.
