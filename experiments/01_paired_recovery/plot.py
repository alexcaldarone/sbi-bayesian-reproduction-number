"""Figure 3 uses its own four examples, separate from the Table 2 cohort."""

from pathlib import Path

from paper_figures import simulations


def render_paper_figure(config: dict, output: Path) -> Path:
    if output.name == ".smoke":
        folder = output
        references = [
            folder / f"mcmc/baseline_{i:03d}/quantiles_all_retained.csv"
            for i in range(config["evaluation"]["n_cases"])
        ]
    else:
        folder = output / "examples"
        references = [
            folder / f"mcmc/index_{i:03d}/quantiles_pooled.csv" for i in config["examples"]["indices"]
        ]
    if (folder / "mcmc").is_dir() and not all(
        path.is_file() and (path.parent / "completed.flag").is_file() for path in references
    ):
        raise ValueError("Incomplete simulation reference fits")
    panels = simulations.fresh_baseline(folder / "evaluations", references)
    return simulations.baseline(panels, output / "simulated_recovery_all_methods.pdf")
