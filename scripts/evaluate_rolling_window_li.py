"""Evaluate paper-style neural rolling marginals on simulations and Swiss data."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from scripts._common import dump_config, make_results_dir, resolve_device, seed_all  # noqa: E402
from scripts._posterior_models import load_model, sample_one_LI  # noqa: E402
from scripts._rolling_window_common import (  # noqa: E402
    load_dataset_metadata,
    parse_length_grid,
    simulate_parents,
)
from sbi_bayesianreproductionnumber.evaluation.rolling_windows import (  # noqa: E402
    RollingWindowConfig,
    marginal_crps,
    rolling_marginal_posterior,
)
from sbi_bayesianreproductionnumber.simulator.data import (  # noqa: E402
    load_ch_range,
    stl_smooth,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m  # noqa: E402


POSTERIOR_COLOR = "#1f77b4"
TRUTH_COLOR = "#202020"
MCMC_COLOR = "#2ca02c"


def _setup_style() -> None:
    """Use the same restrained plotting style as the paper artifacts."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.6,
    })


def _save_figure(fig: plt.Figure, path: Path) -> None:
    """Preserve the historical PNG and add a vector PDF for the paper."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _format_dates(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _load_mean_mcmc_summary(path: str | Path) -> pd.DataFrame | None:
    """Average stored MCMC quantile summaries pointwise across replicates.

    This averages posterior summaries; it does not reconstruct a pooled posterior
    because the source CSV contains quantiles rather than posterior draws.
    """
    path = Path(path)
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    required = {"date", "method", "center", "lower", "upper"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing MCMC summary columns: {sorted(missing)}")
    frame = frame[frame["method"] == "MCMC"].copy()
    if frame.empty:
        raise ValueError(f"{path} has no rows with method == 'MCMC'")
    frame["date"] = pd.to_datetime(frame["date"])
    n_replicates = int(frame["isim"].nunique()) if "isim" in frame else 1
    summary = (
        frame.groupby("date", as_index=False)[["center", "lower", "upper"]]
        .mean()
        .sort_values("date")
    )
    summary["n_mcmc_replicates"] = n_replicates
    return summary


def _checkpoint_spec(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise ValueError("checkpoint must be KIND=PATH")
    kind, path = text.split("=", 1)
    return kind.strip(), path.strip()


def _metrics(truth: np.ndarray, samples_by_day: np.ndarray) -> dict[str, np.ndarray]:
    median = np.median(samples_by_day, axis=1)
    lo, hi = np.quantile(samples_by_day, [0.05, 0.95], axis=1)
    return {
        "error_sq": (median - truth) ** 2,
        "crps": marginal_crps(truth, samples_by_day),
        "coverage90": ((lo <= truth) & (truth <= hi)).astype(float),
        "width90": hi - lo,
    }


def _simulate_test_sets(lengths, metadata, args) -> dict[int, list]:
    """Simulate one paired held-out set for every requested length.

    The returned objects are reused by every rolling checkpoint and by the
    direct variable-length comparator.  Consequently all methods see exactly
    the same latent path, infection path, and detections rather than merely
    sharing a random-number seed.
    """
    sim = metadata["simulator"]
    return {
        int(T): simulate_parents(
            args.n_test,
            int(T),
            lam0=float(sim["lam0"]),
            phi=float(sim["phi"]),
            sigma=float(sim["sigma"]),
            observation=sim["observation"],
            gamma=sim.get("gamma"),
            seed=args.seed + 50_000 + int(T),
        )
        for T in lengths
    }


def _region(result, day: int) -> str:
    if bool(result.warm_start_mask[day]):
        return "warm_start"
    if bool(result.nowcast_mask[day]):
        return "nowcast"
    return "settled"


def _plot_example(item, result, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), sharex=True)
    days = np.arange(result.n_dyn)
    for ax, truth, samples, ylabel in (
        (
            axes[0],
            np.exp(item.L.numpy()),
            np.exp(result.L_samples_by_day.numpy()),
            r"effective reproduction number $R_{e,t}$",
        ),
        (
            axes[1],
            item.I.numpy(),
            result.I_samples_by_day.numpy(),
            "infections",
        ),
    ):
        q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=1)
        ax.fill_between(
            days, q05, q95, color=POSTERIOR_COLOR, alpha=0.18,
            label="90% marginal interval",
        )
        ax.plot(days, q50, color=POSTERIOR_COLOR, lw=1.6,
                label="rolling posterior median")
        ax.plot(days, truth, color=TRUTH_COLOR, lw=1.35,
                label="simulated truth")
        ax.axvspan(
            0, result.config.update_local_start - 1,
            color="#999999", alpha=0.06,
        )
        ax.axvspan(
            result.n_dyn - result.config.stable_days, result.n_dyn - 1,
            color="#d95f02", alpha=0.05,
        )
        ax.set_ylabel(ylabel)
        ax.set_xlabel("latent-day index")
        ax.set_box_aspect(1)
        ax.legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, path)


def _aggregate_summary(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    grouped = []
    for keys, group in frame.groupby(["model", "T", "region", "channel"]):
        grouped.append({
            "model": keys[0],
            "T": keys[1],
            "region": keys[2],
            "channel": keys[3],
            "rmse": float(np.sqrt(group["error_sq"].mean())),
            "crps": float(group["crps"].mean()),
            "coverage90": float(group["coverage90"].mean()),
            "width90": float(group["width90"].mean()),
            "n_day_cases": int(len(group)),
        })
    return pd.DataFrame(grouped)


def _boundary_gate(case_rows: list[dict], seed: int) -> pd.DataFrame:
    frame = pd.DataFrame(case_rows)
    if frame.empty:
        return frame
    rng = np.random.default_rng(seed)
    output = []
    for keys, group in frame.groupby(["model", "T", "channel"]):
        early = group["early_crps"].to_numpy()
        later = group["later_crps"].to_numpy()
        ratios = []
        for _ in range(1000):
            idx = rng.integers(0, len(group), len(group))
            ratios.append(early[idx].mean() / max(later[idx].mean(), 1e-12))
        ratio = float(early.mean() / max(later.mean(), 1e-12))
        lower = float(np.quantile(ratios, 0.025))
        coverage_gap = float(abs(group["early_coverage90"].mean()
                                 - group["later_coverage90"].mean()))
        output.append({
            "model": keys[0],
            "T": keys[1],
            "channel": keys[2],
            "early_vs_later_crps_ratio": ratio,
            "bootstrap_lower95": lower,
            "coverage90_gap": coverage_gap,
            "adaptive_prior_flag": bool(
                (ratio > 1.10 and lower > 1.0) or coverage_gap > 0.05
            ),
        })
    return pd.DataFrame(output)


def _plot_revision(local_frame: pd.DataFrame, out_dir: Path) -> None:
    selected = local_frame[local_frame["lookahead"].isin([1, 7, 21])]
    if selected.empty:
        return
    for channel in ("L", "logI"):
        block = selected[selected["channel"] == channel]
        fig, ax = plt.subplots(figsize=(9, 5))
        for (model, T), group in block.groupby(["model", "T"]):
            group = group.sort_values("lookahead")
            ax.plot(
                group["lookahead"], group["crps"], marker="o",
                label=f"{model}, T={T}",
            )
        ax.set_xticks([1, 7, 21])
        ax.set_xlabel("future observations available for the latent day")
        ax.set_ylabel("CRPS")
        ax.set_title(f"Revision accuracy for {channel}")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        _save_figure(fig, out_dir / "plots" / f"revision_{channel}.png")


def _evaluate_model(loaded, model_name, lengths, metadata, args, out_dir,
                    test_sets: dict[int, list]):
    config = RollingWindowConfig(
        window_size=int(metadata["window_size"]),
        stable_days=int(metadata["stable_days"]),
        stride=1,
        k_m=int(metadata["k_m"]),
    )
    if loaded.observation_length != config.window_size or loaded.n_dyn != config.local_latent_size:
        raise ValueError(f"{model_name} checkpoint geometry disagrees with the dataset")
    sim = metadata["simulator"]
    rows: list[dict] = []
    local_acc = defaultdict(lambda: np.zeros(5, dtype=float))
    gate_cases: list[dict] = []
    revision_rows: list[dict] = []
    seam_rows: list[dict] = []
    for T in lengths:
        test = test_sets[int(T)]
        for test_index, item in enumerate(test):
            case_values = {
                (channel, band): []
                for channel in ("L", "logI") for band in ("early", "later")
            }
            # Every calendar-aligned day can be emitted by multiple windows.
            # Keep those intermediate medians so that posterior revision is
            # measured explicitly instead of being hidden by the final stitch.
            revision_history = {channel: defaultdict(list) for channel in ("L", "logI")}

            def observer(start, L_local, I_local):
                truths = {
                    "L": item.L[start:start + config.local_latent_size].numpy(),
                    "logI": np.log1p(item.I[start:start + config.local_latent_size].numpy()),
                }
                samples = {
                    "L": L_local.numpy().T,
                    "logI": np.log1p(I_local.numpy().T),
                }
                for channel in ("L", "logI"):
                    met = _metrics(truths[channel], samples[channel])
                    medians = np.median(samples[channel], axis=1)
                    for pos in range(config.update_local_start, config.local_latent_size):
                        key = (model_name, T, channel, pos)
                        local_acc[key] += np.array([
                            1.0,
                            met["error_sq"][pos],
                            met["crps"][pos],
                            met["coverage90"][pos],
                            met["width90"][pos],
                        ])
                        if pos < config.update_local_start + 7:
                            case_values[(channel, "early")].append(
                                (met["crps"][pos], met["coverage90"][pos])
                            )
                        elif pos < config.update_local_start + 14:
                            case_values[(channel, "later")].append(
                                (met["crps"][pos], met["coverage90"][pos])
                            )
                    local_start = 0 if start == 0 else config.update_local_start
                    for pos in range(local_start, config.local_latent_size):
                        revision_history[channel][start + pos].append(
                            float(medians[pos])
                        )

            result = rolling_marginal_posterior(
                item.D,
                lambda D_window, n: sample_one_LI(loaded, D_window, n),
                n_samples=args.n_post,
                config=config,
                window_observer=observer,
            )
            channel_values = {
                "L": (item.L.numpy(), result.L_samples_by_day.numpy()),
                "logI": (
                    np.log1p(item.I.numpy()),
                    np.log1p(result.I_samples_by_day.numpy()),
                ),
            }
            for channel, (truth, samples) in channel_values.items():
                met = _metrics(truth, samples)
                for day in range(result.n_dyn):
                    rows.append({
                        "model": model_name,
                        "T": T,
                        "test_index": test_index,
                        "day": day,
                        "region": _region(result, day),
                        "channel": channel,
                        "source_local_position": int(result.source_local_latent_index[day]),
                        **{name: float(value[day]) for name, value in met.items()},
                    })
                early = np.asarray(case_values[(channel, "early")])
                later = np.asarray(case_values[(channel, "later")])
                gate_cases.append({
                    "model": model_name,
                    "T": T,
                    "test_index": test_index,
                    "channel": channel,
                    "early_crps": float(early[:, 0].mean()),
                    "later_crps": float(later[:, 0].mean()),
                    "early_coverage90": float(early[:, 1].mean()),
                    "later_coverage90": float(later[:, 1].mean()),
                })
                # Revision is the change in a day's posterior median when a
                # later window supplies a new estimate.  ``revision_error`` is
                # signed: negative means that the update moved closer to the
                # simulated truth.
                truth_values = item.L.numpy() if channel == "L" else np.log1p(item.I.numpy())
                for day, history in revision_history[channel].items():
                    for update_idx, (previous, current) in enumerate(
                        zip(history[:-1], history[1:]), start=1
                    ):
                        before = abs(previous - truth_values[day])
                        after = abs(current - truth_values[day])
                        revision_rows.append({
                            "model": model_name,
                            "T": T,
                            "test_index": test_index,
                            "channel": channel,
                            "day": int(day),
                            "update_index": update_idx,
                            "revision_abs": abs(current - previous),
                            "revision_error_before": before,
                            "revision_error_after": after,
                            "revision_error_change": after - before,
                        })
            # A seam is a calendar boundary at which the final stitch changes
            # source windows.  Compare the posterior jump with the
            # corresponding truth jump; this distinguishes a visible seam from
            # a genuine sharp change in the epidemic trajectory.
            for channel, (truth, samples) in channel_values.items():
                med = np.median(samples, axis=1)
                starts = result.source_window_start.numpy()
                for day in range(1, result.n_dyn):
                    if starts[day] == starts[day - 1]:
                        continue
                    posterior_jump = abs(float(med[day] - med[day - 1]))
                    truth_jump = abs(float(truth[day] - truth[day - 1]))
                    seam_rows.append({
                        "model": model_name,
                        "T": T,
                        "test_index": test_index,
                        "channel": channel,
                        "day": day,
                        "posterior_jump": posterior_jump,
                        "truth_jump": truth_jump,
                        "jump_error": abs(posterior_jump - truth_jump),
                        "excess_jump": posterior_jump - truth_jump,
                    })
            if test_index == 0:
                _plot_example(
                    item,
                    result,
                    out_dir / "plots" / f"{model_name}_T{T}.png",
                    f"{model_name}: paper-style rolling marginals, T={T}",
                )
                np.savez_compressed(
                    out_dir / f"example_{model_name}_T{T}.npz",
                    truth_L=item.L.numpy(),
                    truth_I=item.I.numpy(),
                    D=item.D.numpy(),
                    L_samples_by_day=result.L_samples_by_day.numpy(),
                    I_samples_by_day=result.I_samples_by_day.numpy(),
                    source_window_start=result.source_window_start.numpy(),
                    source_local_latent_index=result.source_local_latent_index.numpy(),
                    sample_semantics="day-wise marginals; columns are not full paths",
                )
            print(f"[{model_name} T={T}] {test_index + 1}/{len(test)}")
    local_rows = []
    for (model, T, channel, position), values in local_acc.items():
        n, error_sq, crps, coverage, width = values
        local_rows.append({
            "model": model,
            "T": T,
            "channel": channel,
            "local_position": position,
            "lookahead": config.local_latent_size - position,
            "rmse": float(np.sqrt(error_sq / n)),
            "crps": float(crps / n),
            "coverage90": float(coverage / n),
            "width90": float(width / n),
            "n": int(n),
        })
    return rows, local_rows, gate_cases, revision_rows, seam_rows


def _evaluate_direct_model(loaded, model_name, lengths, test_sets, args, out_dir):
    """Evaluate a sequence-native flow-matching checkpoint on paired paths.

    Unlike a rolling checkpoint this model receives all observations in a
    trajectory and emits one posterior over the complete ``T + K_m - 1``
    latent path.  Its rows use ``region=direct`` so they cannot be confused
    with the warm-start/settled/nowcast regions of a stitched marginal run.
    """
    rows: list[dict] = []
    for T in lengths:
        test = test_sets[int(T)]
        for test_index, item in enumerate(test):
            L_s, I_s = sample_one_LI(loaded, item.D, args.n_post)
            channel_values = {
                "L": (item.L.numpy(), L_s.numpy().T),
                "logI": (
                    np.log1p(item.I.numpy()),
                    np.log1p(I_s.numpy().T),
                ),
            }
            for channel, (truth, samples) in channel_values.items():
                met = _metrics(truth, samples)
                for day in range(truth.size):
                    rows.append({
                        "model": model_name,
                        "T": T,
                        "test_index": test_index,
                        "day": day,
                        "region": "direct",
                        "channel": channel,
                        "source_local_position": -1,
                        **{name: float(value[day]) for name, value in met.items()},
                    })
            if test_index == 0:
                _plot_example(
                    item,
                    type("DirectResult", (), {
                        "n_dyn": item.L.numel(),
                        "L_samples_by_day": L_s.T,
                        "I_samples_by_day": I_s.T,
                        "config": type("DirectConfig", (), {
                            "update_local_start": 0,
                            "stable_days": 0,
                        })(),
                    })(),
                    out_dir / "plots" / f"{model_name}_T{T}.png",
                    f"{model_name}: direct variable-length posterior, T={T}",
                )
                np.savez_compressed(
                    out_dir / f"example_{model_name}_T{T}.npz",
                    truth_L=item.L.numpy(),
                    truth_I=item.I.numpy(),
                    D=item.D.numpy(),
                    L_samples_by_day=L_s.numpy().T,
                    I_samples_by_day=I_s.numpy().T,
                    sample_semantics="joint direct posterior draws",
                )
            print(f"[{model_name} T={T}] {test_index + 1}/{len(test)}")
    return rows


def _evaluate_swiss_direct(loaded, model_name, args, out_dir):
    """Apply the variable-length comparator to the full Swiss observation path."""
    dates, D = load_ch_range(
        Path(args.swiss_csv), date.fromisoformat(args.swiss_start),
        date.fromisoformat(args.swiss_end),
    )
    L_s, I_s = sample_one_LI(loaded, D, args.n_post)
    q_L = np.quantile(L_s.numpy(), [0.05, 0.5, 0.95], axis=0)
    q_I = np.quantile(I_s.numpy(), [0.05, 0.5, 0.95], axis=0)
    # The first K_m-1 latent days precede the first observed detection date.
    latent_dates = [
        dates[0] - timedelta(days=K_m - 1 - i)
        for i in range(q_L.shape[1])
    ]
    frame = pd.DataFrame({
        "date": [str(x) for x in latent_dates],
        "L_q05": q_L[0], "L_q50": q_L[1], "L_q95": q_L[2],
        "R_q05": np.exp(q_L[0]), "R_q50": np.exp(q_L[1]), "R_q95": np.exp(q_L[2]),
        "I_q05": q_I[0], "I_q50": q_I[1], "I_q95": q_I[2],
    })
    frame.to_csv(out_dir / f"swiss_{model_name}_marginals.csv", index=False)
    R_mcmc = _load_mean_mcmc_summary(args.mcmc_r_csv)
    I_mcmc = _load_mean_mcmc_summary(args.mcmc_i_csv)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), sharex=True)
    for ax, q, mcmc, ylabel in (
        (axes[0], np.exp(q_L), R_mcmc, r"effective reproduction number $R_{e,t}$"),
        (axes[1], q_I, I_mcmc, "infections"),
    ):
        ax.fill_between(latent_dates, q[0], q[2], color=POSTERIOR_COLOR,
                        alpha=0.18, label="90% marginal interval")
        ax.plot(latent_dates, q[1], color=POSTERIOR_COLOR, lw=1.6,
                label="direct posterior median")
        if mcmc is not None:
            common = pd.DatetimeIndex(latent_dates).intersection(
                pd.DatetimeIndex(mcmc["date"])
            )
            if not common.empty:
                indexed = mcmc.set_index("date").reindex(common)
                ax.fill_between(
                    common,
                    indexed["lower"].to_numpy(dtype=float),
                    indexed["upper"].to_numpy(dtype=float),
                                color=MCMC_COLOR, alpha=0.12,
                                label="mean MCMC 90% summary")
                ax.plot(common, indexed["center"].to_numpy(dtype=float),
                        color=MCMC_COLOR, lw=1.7,
                        label="mean MCMC posterior median")
        ax.set_xlabel("date")
        ax.set_ylabel(ylabel)
        ax.set_box_aspect(1)
        ax.legend(loc="best")
        _format_dates(ax)
    fig.suptitle(f"Swiss direct variable-length posterior ({model_name})")
    fig.tight_layout()
    _save_figure(fig, out_dir / "plots" / f"swiss_{model_name}.png")


def _evaluate_swiss(loaded, model_name, metadata, args, out_dir):
    dates, D = load_ch_range(
        Path(args.swiss_csv), date.fromisoformat(args.swiss_start),
        date.fromisoformat(args.swiss_end),
    )
    config = RollingWindowConfig(
        window_size=int(metadata["window_size"]),
        stable_days=int(metadata["stable_days"]),
        k_m=int(metadata["k_m"]),
    )
    transform = None
    preprocessing_label = "raw"
    if args.swiss_preprocessing == "window_stl":
        transform = (lambda window: stl_smooth(window)[0].clamp_min(0.0))
        preprocessing_label = "window-local STL"
    result = rolling_marginal_posterior(
        D,
        lambda D_window, n: sample_one_LI(loaded, D_window, n),
        n_samples=args.n_post,
        config=config,
        window_transform=transform,
    )
    latent_dates = [dates[0] - timedelta(days=config.k_m - 1) + timedelta(days=i)
                    for i in range(result.n_dyn)]
    quantiles = result.quantiles()
    frame = pd.DataFrame({
        "date": [str(x) for x in latent_dates],
        "L_q05": quantiles["L"][0].numpy(),
        "L_q50": quantiles["L"][1].numpy(),
        "L_q95": quantiles["L"][2].numpy(),
        "R_q05": quantiles["R"][0].numpy(),
        "R_q50": quantiles["R"][1].numpy(),
        "R_q95": quantiles["R"][2].numpy(),
        "I_q05": quantiles["I"][0].numpy(),
        "I_q50": quantiles["I"][1].numpy(),
        "I_q95": quantiles["I"][2].numpy(),
        "source_window_start": result.source_window_start.numpy(),
        "source_local_position": result.source_local_latent_index.numpy(),
    })
    frame.to_csv(out_dir / f"swiss_{model_name}_marginals.csv", index=False)
    R_mcmc = _load_mean_mcmc_summary(args.mcmc_r_csv)
    I_mcmc = _load_mean_mcmc_summary(args.mcmc_i_csv)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), sharex=True)
    for ax, q, mcmc, ylabel in (
        (
            axes[0], quantiles["R"].numpy(), R_mcmc,
            r"effective reproduction number $R_{e,t}$",
        ),
        (axes[1], quantiles["I"].numpy(), I_mcmc, "infections"),
    ):
        ax.fill_between(
            latent_dates, q[0], q[2], color=POSTERIOR_COLOR, alpha=0.18,
            label="90% marginal interval",
        )
        ax.plot(
            latent_dates, q[1], color=POSTERIOR_COLOR, lw=1.6,
            label="rolling posterior median",
        )
        if mcmc is not None:
            neural_dates = pd.DatetimeIndex(latent_dates)
            mcmc_dates = pd.DatetimeIndex(mcmc["date"])
            common = neural_dates.intersection(mcmc_dates)
            if not common.empty:
                indexed = mcmc.set_index("date").reindex(common)
                n_replicates = int(indexed["n_mcmc_replicates"].iloc[0])
                ax.fill_between(
                    common,
                    indexed["lower"].to_numpy(dtype=float),
                    indexed["upper"].to_numpy(dtype=float),
                    color=MCMC_COLOR,
                    alpha=0.12,
                    label="mean MCMC 90% summary",
                )
                ax.plot(
                    common,
                    indexed["center"].to_numpy(dtype=float),
                    color=MCMC_COLOR,
                    lw=1.7,
                    label=f"mean MCMC posterior median ({n_replicates} runs)",
                )
        ax.set_ylabel(ylabel)
        ax.set_xlabel("date")
        ax.set_box_aspect(1)
        ax.legend(loc="best")
        _format_dates(ax)
    fig.suptitle(f"Swiss rolling daily marginals ({model_name}, {preprocessing_label})")
    fig.tight_layout()
    _save_figure(fig, out_dir / "plots" / f"swiss_{model_name}.png")


def run(args) -> Path:
    _setup_style()
    seed_all(args.seed)
    device = resolve_device(args.device)
    metadata = load_dataset_metadata(args.dataset)
    accepted = [int(T) for T, value in metadata["screen"].items() if value["accepted"]]
    lengths = parse_length_grid(args.length_grid) if args.length_grid else accepted
    lengths = [T for T in lengths if T >= int(metadata["window_size"]) and T in accepted]
    if not lengths:
        raise ValueError("no requested evaluation length is accepted by the dataset screen")
    out_dir = make_results_dir(
        root="results/rolling_window_evaluation", suffix=(args.tag or "comparison")
    )
    if args.stable_days is not None and int(metadata["stable_days"]) != args.stable_days:
        raise ValueError(
            f"dataset stable_days={metadata['stable_days']} does not match "
            f"requested --stable-days={args.stable_days}"
        )
    # Simulate once and reuse these parent trajectories for every checkpoint.
    # This is essential for paired method comparisons (and avoids accidentally
    # attributing Monte Carlo variation to a model difference).
    test_sets = _simulate_test_sets(lengths, metadata, args)
    all_rows, all_local, all_gate = [], [], []
    all_revision, all_seam = [], []
    for spec in args.checkpoint:
        kind, path = _checkpoint_spec(spec)
        loaded = load_model(kind, path, device, n_steps=args.n_ode_steps)
        rows, local, gate, revision, seam = _evaluate_model(
            loaded, kind, lengths, metadata, args, out_dir, test_sets
        )
        all_rows.extend(rows)
        all_local.extend(local)
        all_gate.extend(gate)
        all_revision.extend(revision)
        all_seam.extend(seam)
        if args.swiss_data:
            _evaluate_swiss(loaded, kind, metadata, args, out_dir)
    if args.direct_flow_checkpoint:
        direct = load_model(
            "flow_matching", args.direct_flow_checkpoint, device,
            n_steps=args.n_ode_steps,
        )
        direct_name = "flow_matching_direct"
        if direct.observation_length:
            raise ValueError(
                "--direct-flow-checkpoint must be a sequence-native flow-matching "
                "checkpoint (one without fixed observation_length)"
            )
        all_rows.extend(_evaluate_direct_model(
            direct, direct_name, lengths, test_sets, args, out_dir
        ))
        if args.swiss_data:
            _evaluate_swiss_direct(direct, direct_name, args, out_dir)
    daily = pd.DataFrame(all_rows)
    daily.to_csv(out_dir / "daily_marginal_metrics.csv", index=False)
    _aggregate_summary(all_rows).to_csv(out_dir / "summary.csv", index=False)
    local_frame = pd.DataFrame(all_local)
    local_frame.to_csv(out_dir / "local_position_metrics.csv", index=False)
    _plot_revision(local_frame, out_dir)
    revision_frame = pd.DataFrame(all_revision)
    revision_frame.to_csv(out_dir / "posterior_revision_metrics.csv", index=False)
    seam_frame = pd.DataFrame(all_seam)
    seam_frame.to_csv(out_dir / "seam_metrics.csv", index=False)
    if not revision_frame.empty:
        revision_summary = (
            revision_frame.groupby(["model", "T", "channel"], as_index=False)
            .agg(
                mean_revision_abs=("revision_abs", "mean"),
                mean_revision_error_change=("revision_error_change", "mean"),
                median_revision_abs=("revision_abs", "median"),
                n_revisions=("revision_abs", "size"),
            )
        )
    else:
        revision_summary = pd.DataFrame()
    revision_summary.to_csv(out_dir / "posterior_revision_summary.csv", index=False)
    if not seam_frame.empty:
        seam_summary = (
            seam_frame.groupby(["model", "T", "channel"], as_index=False)
            .agg(
                mean_posterior_jump=("posterior_jump", "mean"),
                mean_truth_jump=("truth_jump", "mean"),
                mean_jump_error=("jump_error", "mean"),
                mean_excess_jump=("excess_jump", "mean"),
                n_seams=("posterior_jump", "size"),
            )
        )
    else:
        seam_summary = pd.DataFrame()
    seam_summary.to_csv(out_dir / "seam_summary.csv", index=False)
    _boundary_gate(all_gate, args.seed).to_csv(
        out_dir / "adaptive_prior_gate.csv", index=False
    )
    dump_config(out_dir, vars(args), extras={"dataset_metadata": metadata, "lengths": lengths})
    print(f"done: {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--checkpoint", action="append", required=True, help="KIND=PATH")
    p.add_argument("--length-grid", default="")
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-post", type=int, default=1000)
    p.add_argument("--n-ode-steps", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument(
        "--stable-days", type=int, default=None,
        help="optionally require a particular retained rolling region (the ablation uses 21)",
    )
    p.add_argument(
        "--direct-flow-checkpoint", default=None,
        help="sequence-native flow-matching checkpoint for the non-windowed comparator",
    )
    p.add_argument("--swiss-data", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--swiss-csv", default="data/raw/COVID19Cases_geoRegion_July14.csv")
    p.add_argument("--swiss-start", default="2020-08-31")
    p.add_argument("--swiss-end", default="2021-07-04")
    p.add_argument("--mcmc-r-csv", default="data/raw/posterior_R_quantiles.csv")
    p.add_argument("--mcmc-i-csv", default="data/raw/posterior_I_quantiles.csv")
    p.add_argument(
        "--swiss-preprocessing", choices=("window_stl", "raw"), default="window_stl"
    )
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_test = min(args.n_test, 1)
        args.n_post = min(args.n_post, 4)
        args.n_ode_steps = 1
        args.swiss_data = False
    run(args)


if __name__ == "__main__":
    main()
