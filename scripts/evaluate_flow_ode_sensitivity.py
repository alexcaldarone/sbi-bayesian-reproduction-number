"""Inference-only ODE-step sensitivity for the direct flow-matching posterior."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from scripts._common import dump_config, make_results_dir, resolve_device, seed_all  # noqa: E402
from scripts.evaluate_paired_t100 import (  # noqa: E402
    _case_metrics,
    _load_flow,
    _sample_flow,
    _simulate_shared,
)


def _parse_steps(text: str) -> list[int]:
    values = sorted(set(int(value) for value in text.split(",") if value.strip()))
    if not values or values[0] < 1:
        raise ValueError("--steps must contain positive integers")
    return values


def run(args: argparse.Namespace) -> Path:
    seed_all(args.seed)
    device = resolve_device(args.device)
    model, checkpoint = _load_flow(args.flow_matching_run, device)
    L_true, I_true, D = _simulate_shared(args)
    rows = []
    for n_steps in _parse_steps(args.steps):
        values = defaultdict(list)
        for case in range(args.n_test):
            torch.manual_seed(args.posterior_seed + case)
            L_samples, I_samples = _sample_flow(
                model, D[case], args.n_post, n_steps, args.sample_batch, device
            )
            for channel, truth, samples in (
                ("L", L_true[case], L_samples),
                ("log1p_I", np.log1p(I_true[case]), np.log1p(I_samples)),
            ):
                metrics = _case_metrics(truth, samples)
                for key in ("squared_error", "crps", "coverage90", "coverage95",
                            "width90", "width95"):
                    values[(channel, key)].append(metrics[key])
            print(f"ODE steps={n_steps}: posterior {case + 1}/{args.n_test}")
        for channel in ("L", "log1p_I"):
            stacked = {
                key: np.stack(values[(channel, key)])
                for key in ("squared_error", "crps", "coverage90", "coverage95",
                            "width90", "width95")
            }
            rows.append({
                "n_ode_steps": n_steps,
                "channel": channel,
                "n_test": args.n_test,
                "n_post": args.n_post,
                "rmse_median": float(np.sqrt(stacked["squared_error"].mean())),
                "crps": float(stacked["crps"].mean()),
                "coverage90": float(stacked["coverage90"].mean()),
                "coverage95": float(stacked["coverage95"].mean()),
                "width90": float(stacked["width90"].mean()),
                "width95": float(stacked["width95"].mean()),
            })

    frame = pd.DataFrame(rows)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else make_results_dir(root="results/ode_sensitivity", suffix=args.tag or "flow-matching")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    frame.to_csv(out_dir / "ode_sensitivity.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.0), sharex=True)
    for channel, color in (("L", "#d95f02"), ("log1p_I", "#4c78a8")):
        block = frame[frame["channel"] == channel].sort_values("n_ode_steps")
        for ax, column, ylabel in (
            (axes[0, 0], "rmse_median", "posterior-median RMSE"),
            (axes[0, 1], "crps", "CRPS"),
            (axes[1, 0], "coverage90", "empirical 90% coverage"),
            (axes[1, 1], "width90", "mean 90% width"),
        ):
            ax.plot(block["n_ode_steps"], block[column], "o-", color=color,
                    label=channel)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Euler ODE steps")
    axes[1, 0].axhline(0.9, color="#444444", ls=":", lw=1)
    axes[0, 0].legend()
    fig.suptitle("Flow-matching posterior sensitivity to ODE discretization")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / "figures" / f"ode_sensitivity.{suffix}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)
    dump_config(out_dir, vars(args), extras={"checkpoint": str(checkpoint)})
    print(f"ODE-sensitivity artifacts -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flow-matching-run",
        default="results/2026-07-12-1745-flow-matching-ou-li-6837651",
    )
    parser.add_argument("--steps", default="25,50,100,200")
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--n-post", type=int, default=500)
    parser.add_argument("--sample-batch", type=int, default=128)
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--mean-kind", choices=("flat", "smooth"), default="smooth")
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--simulation-seed", type=int, default=70_000)
    parser.add_argument("--posterior-seed", type=int, default=80_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tag", default="")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        parser.error("--gamma is required with --observation negbin")
    if args.smoke:
        args.steps = "1,2"
        args.n_test = min(args.n_test, 1)
        args.n_post = min(args.n_post, 4)
        args.sample_batch = min(args.sample_batch, 4)
    run(args)


if __name__ == "__main__":
    main()
