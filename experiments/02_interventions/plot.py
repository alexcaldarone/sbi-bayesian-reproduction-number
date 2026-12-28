"""Figure 4 uses the seventh held-out O3 epidemic."""

from pathlib import Path

import numpy as np

from paper_figures import simulations


def render_paper_figure(config: dict, output: Path, mean_R: np.ndarray) -> Path:
    example = simulations.fresh_example(output, "O3", 0 if output.name == ".smoke" else 6)
    change = min(config["evaluation"]["change_day"], config["simulator"]["observation_length"] // 2)
    return simulations.intervention(
        example, mean_R, change, output / "intervention_O3_method_comparison.pdf"
    )
