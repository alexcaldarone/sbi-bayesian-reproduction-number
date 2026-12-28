"""Figure 8 uses joint neural posteriors only."""

from pathlib import Path

from paper_figures import joint


def render_paper_figures(output: Path, *, smoke: bool):
    joint.render(
        output / "swiss_joint.npz",
        output,
        sizes=(64, 64) if smoke else (2000, 1000),
        n_days=39 if smoke else 127,
    )
