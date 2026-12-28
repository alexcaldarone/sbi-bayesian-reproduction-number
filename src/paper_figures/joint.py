"""Swiss joint posterior trajectories and bounded two-dimensional density regions."""

from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

from paper_metrics.scores import central90

from .publication import (
    BAYESFLOW_COLOR,
    CFM_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)

SOURCES = [("BayesFlow", BAYESFLOW_COLOR), ("CFM", CFM_COLOR)]
RANGES = np.array([[0.80, 0.99], [0.03, 0.25]])
N = 128
MASS = np.array([0.90, 0.50, 0.10])


def density(pairs, bandwidth):
    counts, *edges = np.histogram2d(*pairs.T, bins=N, range=RANGES)
    assert counts.sum() == len(pairs)
    grid = gaussian_filter(counts, sigma=bandwidth, mode="reflect")
    grid /= grid.sum()
    ranked = np.sort(grid.ravel())[::-1]
    indices = np.searchsorted(ranked.cumsum(), MASS)
    levels = ranked[indices]
    # Count both components together when a highest-density set is disconnected.
    enclosed = np.array([grid[grid >= value].sum() for value in levels])
    assert np.all(enclosed >= MASS) and np.all(enclosed - MASS <= levels + 1e-12)
    print("Enclosed mass", enclosed.round(6))
    # Draw to the prior limits, without adding cells to the probability calculation.
    xy = [np.r_[v[0], (v[:-1] + v[1:]) / 2, v[-1]] for v in edges]
    return (*xy, np.pad(grid.T, 1, mode="edge"), levels)


def panel(ax, name, color, pairs, bandwidth):
    x, y, field, levels = density(pairs, bandwidth)
    rgb = np.array(to_rgb(color))
    borders = [rgb, rgb, rgb * 0.66]
    fills = [(*rgb, opacity) for opacity in (0.15, 0.422, 0.82)]
    styles = ["--", "-", "-"]
    ax.contourf(x, y, field, levels=np.r_[levels, field.max() * 1.01], colors=fills)
    curves = ax.contour(
        x, y, field, levels=levels, colors=borders, linewidths=[1.4, 1.4, 1.35], linestyles=styles
    )
    print(
        "10% components (phi min, max)",
        [np.round([p[:, 0].min(), p[:, 0].max()], 5) for p in curves.allsegs[-1] if p.size],
    )
    ax.set(
        xlim=RANGES[0],
        ylim=RANGES[1],
        title=name,
        xlabel=r"$\phi$",
        xticks=[0.80, 0.85, 0.90, 0.95, 0.99],
    )
    handles = [
        Patch(
            facecolor=fills[i],
            edgecolor=borders[i],
            linewidth=1.1,
            linestyle=styles[i],
            label=f"{MASS[i]:.0%}",
        )
        for i in (2, 1, 0)
    ]
    ax.legend(
        handles=handles,
        loc="center",
        ncol=3,
        bbox_to_anchor=(0.5, (0.0625 - 0.03) / 0.22),
        handlelength=1.8,
        handletextpad=0.55,
        columnspacing=1.6,
        fontsize=8.5,
        frameon=True,
        framealpha=1,
        edgecolor="none",
        facecolor="white",
        borderpad=0.15,
    )


def render(path, output, *, sizes=(2000, 1000), n_days=127):
    with np.load(path) as f:
        samples = dict(f)
    apply_publication_style()
    dates = np.array([date(2020, 8, 3) + timedelta(days=i) for i in range(n_days)])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    pairs = []
    for (name, color), size in zip(SOURCES, sizes):
        method = name.lower()
        phi, sigma = [samples[method + "_" + k].ravel() for k in ("phi", "sigma")]
        pair = np.column_stack([phi, sigma]).astype(float)
        if (
            pair.shape != (size, 2)
            or not np.isfinite(pair).all()
            or (pair < RANGES[:, 0]).any()
            or (pair > RANGES[:, 1]).any()
        ):
            raise ValueError(f"Bad joint parameter samples for {method}")
        pairs.append(pair)
        print(
            name,
            "posterior medians",
            np.median(pair, axis=0).round(3),
            "correlation",
            round(np.corrcoef(phi, sigma)[0, 1], 3),
        )
        for ax, key in zip(axes, ("R", "I")):
            values = np.exp(samples[method + "_L"]) if key == "R" else samples[method + "_I"]
            if values.shape != (size, n_days) or not np.isfinite(values).all():
                raise ValueError(f"Invalid joint {key} samples")
            q = central90(values)
            keep = dates >= date(2020, 8, 31) if key == "R" else np.ones(len(dates), dtype=bool)
            ax.plot(dates[keep], q[1, keep], label=name, color=color)
            ax.fill_between(dates[keep], q[0, keep], q[2, keep], color=color, alpha=0.16)
    for ax, label in zip(axes, ("Reproduction number", "Infections")):
        ax.set(ylabel=label)
        format_date_axis(ax)
    axes[0].legend()
    save_pdf(fig, output / "joint_trajectories_revised.pdf")
    pooled_sd = np.vstack(pairs).std(axis=0, ddof=1)
    widths = pooled_sd * min(map(len, pairs)) ** (-1 / 6)
    bandwidth = widths / ((RANGES[:, 1] - RANGES[:, 0]) / N)
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), sharey=True, layout="constrained")
    for ax, (name, color), draws in zip(axes, SOURCES, pairs):
        print(name, len(draws), "draws,", np.count_nonzero(draws[:, 0] < 0.82), "below 0.82")
        panel(ax, name, color, draws, bandwidth)
    axes[0].set_ylabel(r"$\sigma$")
    save_pdf(fig, output / "joint_phi_sigma_revised.pdf")
