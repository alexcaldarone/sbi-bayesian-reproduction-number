"""Length sweep for a trained flow-matching (L, I) | D posterior -- no retraining.

Evaluates one frozen checkpoint on fixed-length held-out sets across a grid of T,
resolving every metric by **horizon from the right edge** (h = N_DYN-1-day) so the
pooling confound (short windows are proportionally more prior-dominated left edge)
is removed. The headline output is the coverage-error-vs-horizon "collapse" plot:
if the per-T curves overlap, calibration is length-invariant (H1).

Interpolation vs extrapolation are relative to the model's TRAINING T range
(default flow-matching training is T in [60, 140]).

    PYTHONPATH=src python scripts/eval_length_sweep_flow_matching.py \
        --checkpoint results/.../flow_matching_li.pt --grid 60,80,100,120,140,160,180
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from _common import dump_config, make_results_dir, resolve_device, seed_all  # noqa: E402

from sbi_bayesianreproductionnumber.evaluation.length_stratified import (  # noqa: E402
    per_horizon_metrics,
    right_edge_summary,
)
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve  # noqa: E402


def load_flow_matching(ckpt_path: str, device: str) -> LIFlowMatchingPosterior:
    """Rebuild a frozen flow-matching posterior (self-contained; no cross-branch deps)."""
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
    except RuntimeError as error:
        if "tagged with auto" not in str(error):
            raise
        ckpt = torch.load(ckpt_path, map_location=lambda storage, location: storage)
    model = LIFlowMatchingPosterior(**ckpt.get("ctor", {}))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def simulate_fixed_length_set(n, T_i, *, lam0, phi, sigma, mean_kind,
                              observation, gamma, seed):
    """n OU trajectories all at observation length T_i (mirrors the training simulator)."""
    rng = np.random.default_rng(seed)
    n_dyn = T_i + K_m - 1
    mu = prior_mean_curve(mean_kind, n_dyn)
    Ls, Is, Ds = [], [], []
    for _ in range(n):
        R_e, I_full, D = simulate_epidemic(
            torch.zeros(2), lam0, T=T_i, observation=observation, gamma=gamma, rng=rng,
            latent="ou", latent_params={"phi": phi, "sigma": sigma, "mu": mu},
        )
        Ls.append(torch.log(R_e.clamp(min=1e-30)).float())
        Is.append(I_full[K_w:].float())
        Ds.append(D.float())
    return torch.stack(Ls), torch.stack(Is), torch.stack(Ds)


@torch.no_grad()
def evaluate_length(model, T_i, args, device):
    L_t, I_t, D_t = simulate_fixed_length_set(
        args.n_test, T_i, lam0=args.lam0, phi=args.phi, sigma=args.sigma,
        mean_kind=args.mean_kind, observation=args.observation, gamma=args.gamma,
        seed=args.seed + T_i,
    )
    n_dyn = T_i + K_m - 1
    L_true = L_t.numpy()
    logI_true = np.log1p(I_t.numpy().clip(min=0.0))
    L_samp = np.zeros((args.n_test, args.n_post, n_dyn), dtype=np.float32)
    logI_samp = np.zeros((args.n_test, args.n_post, n_dyn), dtype=np.float32)
    for j in range(args.n_test):
        L_s, I_s = model.sample(D_t[j].to(device), args.n_post, n_steps=args.n_ode_steps)
        L_samp[j] = L_s.cpu().numpy()
        logI_samp[j] = np.log1p(I_s.cpu().numpy().clip(min=0.0))
    return {
        "T": T_i, "n_dyn": n_dyn,
        "L": per_horizon_metrics(L_true, L_samp),
        "logI": per_horizon_metrics(logI_true, logI_samp),
    }


def _compact(ph: dict) -> dict:
    """JSON-able per-channel summary + the 90% coverage-error-by-horizon list (h=0..)."""
    return {
        "rmse_overall": float(ph["rmse_day"].mean()),
        "width95_overall": float(ph["width95_day"].mean()),
        "crps_overall": float(ph["crps_day"].mean()),
        "coverage_overall": {f"{lv:.2f}": float(ph["coverage_day"][lv].mean())
                             for lv in ph["coverage_day"]},
        # reverse day-arrays so index = horizon h (0 = most recent day)
        "coverage_error_by_horizon_90": ph["coverage_error_day"][0.9][::-1].tolist(),
        "width95_by_horizon": ph["width95_day"][::-1].tolist(),
        **right_edge_summary(ph),  # keys already prefixed 'right_edge_'
    }


def plot_collapse(results, out_dir, hmax=70):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for res in results:
        h = np.arange(res["n_dyn"])
        cov_err = res["L"]["coverage_error_day"][0.9][::-1]  # h=0..
        crps = res["L"]["crps_day"][::-1]
        top = min(hmax, res["n_dyn"])
        axes[0].plot(h[:top], cov_err[:top], lw=1.8, label=f"T={res['T']}")
        axes[1].plot(h[:top], crps[:top], lw=1.8, label=f"T={res['T']}")
    axes[0].axvline(K_m, color="gray", ls=":", lw=1)
    axes[0].set_title("L 90% coverage error vs horizon-from-end")
    axes[0].set_xlabel("horizon h (0 = most recent day)")
    axes[0].set_ylabel("|empirical - 0.90|")
    axes[0].legend(fontsize=8)
    axes[1].axvline(K_m, color="gray", ls=":", lw=1, label=f"K_m={K_m}")
    axes[1].set_title("L CRPS vs horizon-from-end")
    axes[1].set_xlabel("horizon h (0 = most recent day)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Flow-matching accuracy by horizon and sequence length")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / "plots" / f"length_horizon_collapse.{suffix}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)


def training_range(checkpoint_path, override):
    """(min_T, max_T) to shade: --train-range override, else the checkpoint's run config."""
    if override:
        try:
            lo, hi = (int(x) for x in override.split(","))
            return lo, hi
        except (ValueError, TypeError):
            print(f"warning: could not parse --train-range {override!r}; not shading")
            return None
    try:  # results/<run>/checkpoints/*.pt -> results/<run>/config.json
        cfg = json.load(open(Path(checkpoint_path).resolve().parents[1] / "config.json"))
        return int(cfg["min_T"]), int(cfg["max_T"])
    except Exception:
        return None


def plot_summary_vs_T(summary, out_dir, channel, train_range=None):
    """Scalar metrics (whole-path + right-edge nowcast) vs series length T."""
    Ts = sorted(int(t) for t in summary)
    blk = {T: summary[str(T)][channel] for T in Ts}

    def shade(ax):
        if train_range:
            ax.axvspan(train_range[0], train_range[1], color="tab:green", alpha=0.10,
                       lw=0, label="training range")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
    panels = [
        ("CRPS (lower = better)", "crps_overall", "right_edge_crps"),
        ("median RMSE (lower = better)", "rmse_overall", "right_edge_rmse"),
        ("mean 95% band width", "width95_overall", "right_edge_width95"),
    ]
    for ax, (title, ov, re) in zip(axes.flat[:3], panels):
        shade(ax)
        ax.plot(Ts, [blk[T][ov] for T in Ts], "o-", color="tab:blue", label="whole path")
        ax.plot(Ts, [blk[T][re] for T in Ts], "s--", color="tab:orange",
                label="right edge (nowcast)")
        ax.set_title(title); ax.set_xlabel("series length T"); ax.legend(fontsize=8)
    ax = axes.flat[3]; shade(ax)
    ax.axhline(0, color="gray", lw=0.8)
    ax.plot(Ts, [abs(blk[T]["coverage_overall"]["0.90"] - 0.9) for T in Ts], "o-",
            color="tab:blue", label="whole path")
    ax.plot(Ts, [blk[T]["right_edge_coverage_error"] for T in Ts], "s--",
            color="tab:orange", label="right edge (nowcast)")
    ax.set_title("90% coverage error  |empirical - 0.90|  (0 = calibrated)")
    ax.set_xlabel("series length T"); ax.legend(fontsize=8)
    fig.suptitle(f"Flow-matching length evaluation ({channel})")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / "plots" / f"length_summary_vs_T_{channel}.{suffix}",
                    dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_reliability(summary, out_dir, channels=("L", "logI")):
    """Empirical vs nominal coverage per length; below the diagonal = overconfident."""
    Ts = sorted(int(t) for t in summary)
    levels = [0.5, 0.8, 0.9, 0.95]
    fig, axes = plt.subplots(1, len(channels), figsize=(6 * len(channels), 5.5),
                             squeeze=False)
    for ax, ch in zip(axes[0], channels):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for T in Ts:
            cov = summary[str(T)][ch]["coverage_overall"]
            ax.plot(levels, [cov[f"{lv:.2f}"] for lv in levels], "o-", label=f"T={T}")
        ax.set_xlim(0.4, 1); ax.set_ylim(0.2, 1)
        ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
        ax.set_title(f"{ch}: below diagonal = overconfident"); ax.legend(fontsize=8)
    fig.suptitle("Reliability by series length")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / "plots" / f"length_reliability.{suffix}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)


def write_scalar_table(summary, out_dir):
    """Write one tidy row per sequence length and posterior channel."""
    import pandas as pd

    rows = []
    for T_text, channels in summary.items():
        for channel in ("L", "logI"):
            block = channels[channel]
            rows.append({
                "T": int(T_text),
                "channel": channel,
                "rmse_median": block["rmse_overall"],
                "crps": block["crps_overall"],
                "coverage90": block["coverage_overall"]["0.90"],
                "coverage95": block["coverage_overall"]["0.95"],
                "width95": block["width95_overall"],
                "right_edge_rmse": block["right_edge_rmse"],
                "right_edge_crps": block["right_edge_crps"],
                "right_edge_coverage_error90": block["right_edge_coverage_error"],
            })
    frame = pd.DataFrame(rows).sort_values(["channel", "T"])
    frame.to_csv(out_dir / "length_sweep_summary.csv", index=False)
    return frame


def plot_main_length_figure(frame, out_dir):
    """Compact supporting figure for the paper; L only, one metric per column."""
    block = frame[frame["channel"] == "L"].sort_values("T")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    for ax, column, ylabel in (
        (axes[0], "rmse_median", "posterior-median RMSE"),
        (axes[1], "coverage90", "empirical 90% coverage"),
        (axes[2], "crps", "CRPS"),
    ):
        ax.plot(block["T"], block[column], "o-", color="#d95f02", lw=1.7)
        if column == "coverage90":
            ax.axhline(0.9, color="#444444", ls=":", lw=1)
        ax.set_xlabel("observation length T")
        ax.set_ylabel(ylabel)
    fig.suptitle("Direct flow matching across trained sequence lengths")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / "plots" / f"length_main.{suffix}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="flow-matching *.pt (state_dict+ctor)")
    p.add_argument("--grid", default="60,80,100,120,140,160,180",
                   help="comma-separated observation lengths T")
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--mean-kind", choices=["flat", "smooth"], default="smooth")
    p.add_argument("--lam0", type=float, default=300.0)
    p.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-post", type=int, default=1000)
    p.add_argument("--n-ode-steps", type=int, default=100)
    p.add_argument("--train-range", default=None,
                   help="MIN,MAX to shade as the training range; auto-read from the "
                        "checkpoint's run config if omitted")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required when --observation negbin")
    grid = [int(x) for x in args.grid.split(",") if x.strip()]
    if args.smoke:
        grid = [t for t in (60, 100, 140) if t in grid] or [100]
        args.n_test, args.n_post, args.n_ode_steps = min(args.n_test, 3), min(args.n_post, 8), 5

    device = resolve_device(args.device)
    seed_all(args.seed)
    print(f"loading flow_matching <- {args.checkpoint}  (device={device})")
    model = load_flow_matching(args.checkpoint, device)

    out_dir = make_results_dir(root="results/length_sweep",
                               suffix=f"flow-matching{('-' + args.tag) if args.tag else ''}")
    print(f"results dir: {out_dir}\ngrid T = {grid}")

    results, summary = [], {}
    for T_i in grid:
        print(f"=== T = {T_i} (N_DYN={T_i + K_m - 1}) ===")
        res = evaluate_length(model, T_i, args, device)
        results.append(res)
        summary[str(T_i)] = {"n_dyn": res["n_dyn"],
                             "L": _compact(res["L"]), "logI": _compact(res["logI"])}

    with (out_dir / "length_sweep_metrics.json").open("w") as f:
        json.dump(summary, f, indent=2)
    scalar = write_scalar_table(summary, out_dir)
    dump_config(out_dir, vars(args), extras={"grid": grid, "checkpoint": args.checkpoint})
    tr = training_range(args.checkpoint, args.train_range)
    plot_collapse(results, out_dir)
    for ch in ("L", "logI"):
        plot_summary_vs_T(summary, out_dir, ch, tr)
    plot_reliability(summary, out_dir)
    plot_main_length_figure(scalar, out_dir)
    print(f"\nDone. Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
