# Simulation-Based Inference for Time-Varying Epidemic Reproduction Numbers

Replication code for the paper by Alex John Caldarone and Fabio Sigrist.

## Reproduce the paper

Install [uv](https://docs.astral.sh/uv/) and run this command from the repository root.

```bash
uv run --no-project experiments/reproduce.py
```

Open `outputs/paper/` for Tables 1–9 (CSV) and Figures 3–12 (PDF). The command checks the [saved inputs](experiments/inputs/) and verifies 498 values against the printed tables. It needs only a CPU and the Python packages uv installs automatically. Add `--tables-only` to skip plotting.

## Run new experiments

Start with the [experiment guide](experiments/README.md) for setup and a small CPU test. The [source guide](src/README.md) explains how the neural models and MCMC use the data.

| Study | Paper results | Instructions |
|---|---|---|
| Study settings and baseline recovery | Tables 1–2, Figure 3 | [01](experiments/01_paired_recovery/) |
| Interventions | Table 3, Figure 4 | [02](experiments/02_interventions/) |
| Count misspecification | Table 4, Figure 5 | [03](experiments/03_count_misspecification/) |
| Runtime | Table 5 | [07](experiments/07_horizon_scaling/) then [06](experiments/06_runtime/) |
| Switzerland, 100 days | Table 6, Figure 7 | [04](experiments/04_swiss_application/) |
| Switzerland, 308 days | Table 7, Figure 9 | [05](experiments/05_long_period_rolling/) then [07](experiments/07_horizon_scaling/) |
| Joint AR(1) inference | Table 8, Figure 8 | [08](experiments/08_ar1_parameter_sensitivity/) |
| Observation length | Table 9, Figure 6 | [07](experiments/07_horizon_scaling/) |
| EU/EEA countries | Figures 10–12 | [09](experiments/09_eu_application/) |

## Citation and licensing

See [CITATION.cff](CITATION.cff) for citation details. The [MIT license](LICENSE) covers original project code. The [adapted R routines](src/R/kunsch_sigrist/SOURCE.md) and [public datasets](data/raw/README.md) have separate attribution and reuse terms.
