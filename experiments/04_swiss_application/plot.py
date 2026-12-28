"""Figure 7 from the daily curves produced by Experiment 04."""

from pathlib import Path

import pandas as pd

from paper_figures import swiss
from paper_metrics.swiss import fresh_fixed


def render_paper_figures(config: dict, output: Path) -> list[Path]:
    frame = pd.read_csv(output / "swiss_comparison.csv", parse_dates=["date"])
    curves = fresh_fixed(config, frame)
    return [swiss.matched(curves, output / "swiss_fixed_matched.pdf", strict=False)]
