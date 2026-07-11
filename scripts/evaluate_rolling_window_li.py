"""Evaluate paper-style neural rolling marginals on simulations and Swiss data."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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


def _region(result, day: int) -> str:
    if bool(result.warm_start_mask[day]):
        return "warm_start"
    if bool(result.nowcast_mask[day]):
        return "nowcast"
    return "settled"


def _plot_example(item, result, path: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    days = np.arange(result.n_dyn)
    for ax, truth, samples, ylabel in (
        (axes[0], item.L.numpy(), result.L_samples_by_day.numpy(), "L = log R"),
        (axes[1], np.log1p(item.I.numpy()), np.log1p(result.I_samples_by_day.numpy()), "log1p(I)"),
    ):
        q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=1)
        ax.fill_between(days, q05, q95, alpha=0.25, label="90% marginal interval")
        ax.plot(days, q50, label="marginal median")
        ax.plot(days, truth, color="black", lw=1.2, label="truth")
        ax.axvspan(0, result.config.update_local_start - 1, color="C1", alpha=0.08)
        ax.axvspan(result.n_dyn - result.config.stable_days, result.n_dyn - 1,
                   color="C3", alpha=0.08)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("global latent-day index")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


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
        fig.savefig(out_dir / "plots" / f"revision_{channel}.png", dpi=130)
        plt.close(fig)


def _evaluate_model(loaded, model_name, lengths, metadata, args, out_dir):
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
    for T in lengths:
        test = simulate_parents(
            args.n_test,
            T,
            lam0=float(sim["lam0"]),
            phi=float(sim["phi"]),
            sigma=float(sim["sigma"]),
            observation=sim["observation"],
            gamma=sim.get("gamma"),
            seed=args.seed + 50_000 + T,
        )
        for test_index, item in enumerate(test):
            case_values = {
                (channel, band): []
                for channel in ("L", "logI") for band in ("early", "later")
            }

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
    return rows, local_rows, gate_cases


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
    R_reference = np.full(result.n_dyn, np.nan)
    R_cache = Path("data/raw/R_true_cache.json")
    if R_cache.exists():
        values = np.asarray(json.loads(R_cache.read_text()).get("R.true", []), dtype=float)
        R_reference[:min(len(values), result.n_dyn)] = values[:result.n_dyn]
    I_reference = np.full(result.n_dyn, np.nan)
    I_cache = Path("data/raw/I_true_poisson.csv")
    if I_cache.exists():
        values = pd.read_csv(I_cache)["I"].to_numpy(dtype=float)[12:]
        I_reference[:min(len(values), result.n_dyn)] = values[:result.n_dyn]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, q, reference, ylabel in (
        (axes[0], quantiles["R"].numpy(), R_reference, "R"),
        (axes[1], quantiles["I"].numpy(), I_reference, "I"),
    ):
        ax.fill_between(latent_dates, q[0], q[2], alpha=0.25, label="90% interval")
        ax.plot(latent_dates, q[1], lw=1.1, label="marginal median")
        mask = np.isfinite(reference)
        if mask.any():
            ax.plot(np.asarray(latent_dates)[mask], reference[mask], color="black",
                    lw=1.0, label="cached reference")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("date")
    fig.suptitle(f"Swiss rolling daily marginals ({model_name}, {preprocessing_label})")
    fig.tight_layout()
    fig.savefig(out_dir / "plots" / f"swiss_{model_name}.png", dpi=130)
    plt.close(fig)


def run(args) -> Path:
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
    all_rows, all_local, all_gate = [], [], []
    for spec in args.checkpoint:
        kind, path = _checkpoint_spec(spec)
        loaded = load_model(kind, path, device, n_steps=args.n_ode_steps)
        rows, local, gate = _evaluate_model(
            loaded, kind, lengths, metadata, args, out_dir
        )
        all_rows.extend(rows)
        all_local.extend(local)
        all_gate.extend(gate)
        if args.swiss_data:
            _evaluate_swiss(loaded, kind, metadata, args, out_dir)
    daily = pd.DataFrame(all_rows)
    daily.to_csv(out_dir / "daily_marginal_metrics.csv", index=False)
    _aggregate_summary(all_rows).to_csv(out_dir / "summary.csv", index=False)
    local_frame = pd.DataFrame(all_local)
    local_frame.to_csv(out_dir / "local_position_metrics.csv", index=False)
    _plot_revision(local_frame, out_dir)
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
    p.add_argument("--swiss-data", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--swiss-csv", default="data/raw/COVID19Cases_geoRegion_July14.csv")
    p.add_argument("--swiss-start", default="2020-08-31")
    p.add_argument("--swiss-end", default="2021-07-04")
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
