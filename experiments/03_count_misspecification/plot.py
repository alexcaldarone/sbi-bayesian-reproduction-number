"""The two rows of Figure 5, paired by latent trajectory."""

from pathlib import Path

from paper_figures import simulations


def render_paper_figures(config: dict, output: Path) -> list[Path]:
    cases = {g: simulations.fresh_example(output, f"gamma_{g}", 0) for g in (100, 10)}
    return [simulations.negative_binomial(cases, output / "negative_binomial.pdf")]
