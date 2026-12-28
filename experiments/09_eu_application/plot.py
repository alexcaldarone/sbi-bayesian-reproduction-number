"""Figures 10–12 from the country quantiles summarized in Experiment 09."""

from datetime import date, timedelta
from pathlib import Path

from paper_figures.publication import european_panels


def render_paper_figure(config: dict, output: Path) -> Path:
    evaluation, sim = config["evaluation"], config["simulator"]
    start = date.fromisoformat(str(evaluation["window_start"])) - timedelta(days=sim["k_m"])
    return european_panels(
        output / "europe.npz",
        output,
        start,
        n_countries=1 if output.name == ".smoke" else len(evaluation["countries"]),
        n_days=sim["observation_length"] + sim["k_m"] - 1,
        require_reference=(output / "mcmc").is_dir(),
    )
