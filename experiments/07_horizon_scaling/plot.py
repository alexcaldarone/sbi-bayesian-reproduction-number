"""Accuracy at five horizons and the optional long-period Swiss comparison."""

from pathlib import Path

import pandas as pd

from paper_figures import horizon, swiss
from paper_metrics import swiss as swiss_data


def render_paper_figures(config: dict, output: Path, rolling_output: Path):
    horizon.render(
        pd.read_csv(output / "horizon_metrics.csv"), output / "horizon_accuracy_revised.pdf"
    )
    if 308 not in config["evaluation"]["horizons"]:
        return
    mcmc = rolling_output / "mcmc_tau_quantiles.csv"
    paths = [mcmc]
    for method in ("bayesflow", "cfm"):
        paths.extend(
            [output / f"swiss_direct_{method}.npz", rolling_output / f"rolling_{method}.npz"]
        )
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print("Skipping Table 7 and Figure 9. Missing inputs", *missing)
        return
    curves = swiss_data.long_series(output, mcmc, rolling_output)
    summary = swiss_data.summarize(curves, long=True)
    swiss_data.comparison_table(summary).to_csv(output / "swiss_long_agreement.csv", index=False)
    swiss.long_period(curves, output / "swiss_direct_vs_rolling.pdf")
