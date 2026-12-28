"""Figures 3–5 share the same renderers for archived and newly fitted posteriors."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from paper_metrics.scores import QUANTILES, indexed_intervals

from .publication import (
    TRUTH_COLOR,
    TRUTH_LABEL,
    apply_publication_style,
    method_line_style,
    save_pdf,
    simulation_legend,
)

DAYS = np.arange(-27, 100)
LABELS = {"bayesflow": "BayesFlow", "flow_matching": "CFM", "mcmc": "MCMC"}

Panel = tuple[np.ndarray, dict[str, np.ndarray]]  # truth and method -> (lower, median, upper)
Example = dict[str, Panel]  # R and I


def _style():
    apply_publication_style()
    # Typography for the full-width simulation panels.
    plt.rcParams.update(
        {
            "axes.labelsize": 10,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#4f555b",
            "grid.color": "#dee1e5",
            "grid.alpha": 0.85,
            "grid.linewidth": 0.48,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 9.5,
        }
    )


def fmt(ax, variable, showx, days):
    ax.set(
        xlim=(-28, 100),
        xticks=[-20, 0, 20, 40, 60, 80, 99],
        ylabel={"R": r"$R_{e,t}$", "I": "Infections", "mu": r"$\exp\{\mu(t)\}$"}[variable],
    )
    if len(days) != len(DAYS):
        ax.set_xlim(days[0], days[-1])
    ax.tick_params(labelbottom=showx)
    if showx:
        ax.set_xlabel("Latent day", labelpad=2)
    if variable == "I":
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_ylim(bottom=0)
    if variable != "mu":
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 4, 5, 10]))


def plot(ax, truth, quant, var="R", showx=True, *, days=DAYS):
    if truth.shape != days.shape or not np.isfinite(truth).all():
        raise ValueError(f"Expected {days.size} finite values for {var}")
    for method, label in LABELS.items():
        if method not in quant:
            continue
        style = method_line_style(method, layout="simulation")
        values = quant[method]
        if (
            values.shape != (3, days.size)
            or not np.isfinite(values).all()
            or (np.diff(values, axis=0) < 0).any()
        ):
            raise ValueError(f"Invalid {method} interval for {var}")
        lo, mid, hi = values
        ax.fill_between(
            days,
            lo,
            hi,
            alpha=0.135,
            facecolor=style["color"],
            lw=0,
            zorder=0.9 if method == "mcmc" else 1,
        )
        ax.plot(days, mid, label=label, **style)
    ax.plot(days, truth, label=TRUTH_LABEL, **method_line_style("truth", layout="simulation"))
    ax.margins(y=0.085)
    fmt(ax, var, showx, days)


def baseline(panels: list[Panel], path: Path) -> Path:
    """Figure 3. The smoke preview has only two cases."""
    _style()
    fig = Figure(figsize=(7.4, 4.35))
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.085, bottom=0.115, right=0.984, top=0.899, hspace=0.16, wspace=0.228)
    for i, ax in enumerate(axes.flat):
        if i >= len(panels):
            ax.set_visible(False)
            continue
        truth, quant = panels[i]
        plot(ax, truth, quant, showx=i >= len(panels) - 2, days=DAYS[: len(truth)])
    simulation_legend(fig, axes.flat[0], height=0.956)
    return save_pdf(fig, path, preserve_page_size=True)


def intervention(example: Example, log_mean: np.ndarray, change_day: int, path: Path) -> Path:
    """Figure 4. The intervention affects the generating mean only."""
    _style()
    fig = Figure(figsize=(7.4, 4.8))
    axes = fig.subplots(3, 1, gridspec_kw={"height_ratios": [0.55, 1, 1]})
    fig.subplots_adjust(left=0.14, bottom=0.1, right=0.974, top=0.903, hspace=0.14)
    days = DAYS[: len(log_mean)]
    axes[0].plot(days, np.exp(log_mean), color=TRUTH_COLOR, lw=1.45)
    axes[0].set(ylim=(0.58, 1.42), yticks=[0.7, 1.0, 1.3])
    fmt(axes[0], "mu", False, days)
    axes[0].text(
        change_day + 2, 1.29, f"Day {change_day}", fontsize=8.5, va="center", color="#434851"
    )
    for ax in axes:
        ax.axvline(change_day, lw=1.0, ls=(0, (2, 2)), color="#767981", zorder=2)
    for ax, target in zip(axes[1:], ("R", "I")):
        plot(ax, *example[target], var=target, showx=target == "I", days=days)
    fig.align_ylabels(axes)
    simulation_legend(fig, axes[1], height=0.958)
    return save_pdf(fig, path, preserve_page_size=True)


def negative_binomial(examples: dict[int, Example], path: Path) -> Path:
    """Figure 5. Use manuscript bounds wherever they contain the fitted intervals."""
    np.testing.assert_allclose(examples[100]["R"][0], examples[10]["R"][0])
    _style()
    fig = Figure(figsize=(7.4, 4.82))
    axs = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.08, bottom=0.102, right=0.982, top=0.91, hspace=0.27, wspace=0.325)
    for r, gamma in enumerate((100, 10)):
        for j, target in enumerate(("R", "I")):
            ax = axs[r, j]
            truth, quant = examples[gamma][target]
            plot(ax, truth, quant, target, showx=r == 1, days=DAYS[: len(truth)])
            low, high = (0.52, 1.75) if target == "R" else (0, 1100)
            if all(low <= a.min() and a.max() <= high for a in (truth, *quant.values())):
                ax.set_ylim(low, high)
                ax.set_yticks([0.6, 0.9, 1.2, 1.5] if target == "R" else [0, 250, 500, 750, 1000])
            ax.text(
                0.025,
                0.94,
                rf"$\gamma={gamma}$",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=9.4,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1},
            )
    simulation_legend(fig, axs.flat[0], height=0.96)
    return save_pdf(fig, path, preserve_page_size=True)


def _saved_example(data: pd.DataFrame, dataset: str) -> Example:
    example = {}
    for target in ("R", "I"):
        subset = data[(data.dataset == dataset) & (data.target == target)].sort_values("day")
        quant = {}
        truth = subset[subset.method == "bayesflow"].truth.to_numpy()
        for method in LABELS:
            rows = subset[subset.method == method]
            np.testing.assert_array_equal(rows.day, DAYS)
            np.testing.assert_allclose(rows.truth, truth)
            quant[method] = rows[QUANTILES].to_numpy().T
        example[target] = truth, quant
    return example


def render(results: Path, output: Path):
    """Adapt the archived posterior summaries to the three shared figure layouts."""
    panels = []
    with np.load(results / "examples.npz") as samples:
        for index in (10, 60, 110, 160):
            key = f"index_{index:03d}"
            q = {method: samples[key + "_" + method] for method in LABELS}
            truth = samples[key + "_truth"]
            if truth.shape != DAYS.shape:
                raise ValueError(f"{key} must cover all {len(DAYS)} latent days")
            panels.append((truth, q))
    baseline(panels, output / "baseline_examples.pdf")

    frame = pd.read_csv(results / "shift_examples.csv.gz")
    log_mean = np.load(results / "o3_mean.npy")
    np.testing.assert_allclose(np.exp(log_mean[[76, 79]]), [1.3, 0.7], atol=1e-6)
    intervention(_saved_example(frame, "O3_006"), log_mean, 50, output / "rapid_intervention.pdf")
    cases = {g: _saved_example(frame, f"gamma_{g}_000") for g in (100, 10)}
    negative_binomial(cases, output / "negative_binomial.pdf")


def _neural_curves(evaluations: Path) -> dict:
    return {
        label: json.loads((evaluations / f"{stem}.json").read_text())["curves"]
        for label, stem in (("bayesflow", "bayesflow_cnn_lstm"), ("flow_matching", "cfm"))
    }


def _fresh_panel(neural: dict, reference: pd.DataFrame | None, target: str, case: int) -> Panel:
    truth = np.asarray(neural["bayesflow"][target]["truth"][case], dtype=float)
    np.testing.assert_allclose(neural["flow_matching"][target]["truth"][case], truth)
    curves = {
        label: np.asarray(
            [data[target][k][case] for k in ("lower", "median", "upper")], dtype=float
        )
        for label, data in neural.items()
    }
    if reference is not None:
        curves["mcmc"] = indexed_intervals(reference, target, len(truth))
    return truth, curves


def fresh_baseline(evaluations: Path, references: list[Path]) -> list[Panel]:
    neural = _neural_curves(evaluations)
    panels = []
    for case, path in enumerate(references):
        reference = pd.read_csv(path) if path.is_file() else None
        panels.append(_fresh_panel(neural, reference, "R", case))
    return panels


def fresh_example(output: Path, setting: str, case: int) -> Example:
    neural = _neural_curves(output / "evaluations" / setting)
    path = output / f"mcmc/{setting}_{case:03d}/quantiles_all_retained.csv"
    reference = pd.read_csv(path) if path.is_file() else None
    return {target: _fresh_panel(neural, reference, target, case) for target in ("R", "I")}
