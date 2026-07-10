"""Length sweep for a trained flow-matching (L, I) | D posterior -- no retraining.

Evaluates one frozen checkpoint on fixed-length held-out sets across a grid of T,
resolving every metric by **horizon from the right edge** (h = N_DYN-1-day) so the
pooling confound (short windows are proportionally more prior-dominated left edge)
is removed. The headline output is the coverage-error-vs-horizon "collapse" plot:
if the per-T curves overlap, calibration is length-invariant (H1).

Interpolation vs extrapolation are relative to the model's TRAINING T range
(default flow-matching training is T in [60, 140]).

    PYTHONPATH=src python scripts/eval_length_sweep_flow_matching.py \
        --checkpoint results/.../flow_matching_li.pt --grid 40,60,100,140,180
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plotly.subplots import make_subplots

from _common import dump_config, make_results_dir, resolve_device, seed_all

from sbi_bayesianreproductionnumber.evaluation.figure_io import (
    PALETTE,
    add_line,
    apply_style,
    color_for,
    save_vector,
)
from sbi_bayesianreproductionnumber.evaluation.length_stratified import (
    per_horizon_metrics,
    right_edge_summary,
)
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve


def load_flow_matching(ckpt_path: str, device: str) -> LIFlowMatchingPosterior:
    """Rebuild a frozen flow-matching posterior (self-contained; no cross-branch deps)."""
    ckpt = torch.load(ckpt_path, map_location=device)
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
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "L 90% coverage error vs horizon-from-end", "L CRPS vs horizon-from-end"))
    for i, res in enumerate(results):
        h = np.arange(res["n_dyn"])
        cov_err = res["L"]["coverage_error_day"][0.9][::-1]  # h=0..
        crps = res["L"]["crps_day"][::-1]
        top = min(hmax, res["n_dyn"])
        c = color_for(i)
        add_line(fig, h[:top], cov_err[:top], color=c, name=f"T={res['T']}",
                 width=1.8, row=1, col=1)
        add_line(fig, h[:top], crps[:top], color=c, width=1.8, row=1, col=2)
    fig.add_vline(x=K_m, line_dash="dot", line_color=PALETTE["gray"],
                  annotation_text=f"K_m={K_m}", row=1, col=1)
    fig.add_vline(x=K_m, line_dash="dot", line_color=PALETTE["gray"], row=1, col=2)
    fig.update_xaxes(title_text="horizon h (0 = most recent day)")
    fig.update_yaxes(title_text="|empirical - 0.90|", row=1, col=1)
    fig.update_yaxes(title_text="L CRPS", row=1, col=2)
    apply_style(fig, subplots=True, legend_inside=False, width=1050, height=460)
    save_vector(fig, out_dir / "plots" / "length_horizon_collapse")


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
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "CRPS (lower = better)", "median RMSE (lower = better)",
        "mean 95% band width",
        "90% coverage error  |empirical - 0.90|  (0 = calibrated)"))

    def shade(row, col, annotate=False):
        if train_range:
            fig.add_vrect(x0=train_range[0], x1=train_range[1],
                          fillcolor=PALETTE["green"], opacity=0.10, line_width=0,
                          annotation_text="training range" if annotate else None,
                          row=row, col=col)

    panels = [
        ("crps_overall", "right_edge_crps", 1, 1),
        ("rmse_overall", "right_edge_rmse", 1, 2),
        ("width95_overall", "right_edge_width95", 2, 1),
    ]
    first = True
    for ov, re, r, c in panels:
        shade(r, c, annotate=first)
        add_line(fig, Ts, [blk[T][ov] for T in Ts], color=PALETTE["blue"], markers=True,
                 name="whole path" if first else None, row=r, col=c)
        add_line(fig, Ts, [blk[T][re] for T in Ts], color=PALETTE["orange"], dash="dash",
                 markers=True, name="right edge (nowcast)" if first else None, row=r, col=c)
        first = False
    shade(2, 2)
    fig.add_hline(y=0, line_color=PALETTE["gray"], line_width=0.8, row=2, col=2)
    add_line(fig, Ts, [abs(blk[T]["coverage_overall"]["0.90"] - 0.9) for T in Ts],
             color=PALETTE["blue"], markers=True, row=2, col=2)
    add_line(fig, Ts, [blk[T]["right_edge_coverage_error"] for T in Ts],
             color=PALETTE["orange"], dash="dash", markers=True, row=2, col=2)
    fig.update_xaxes(title_text="series length T")
    apply_style(fig, subplots=True, width=1000, height=780)
    save_vector(fig, out_dir / "plots" / f"length_summary_vs_T_{channel}")


def plot_reliability(summary, out_dir, channels=("L", "logI")):
    """Empirical vs nominal coverage per length; below the diagonal = overconfident."""
    Ts = sorted(int(t) for t in summary)
    levels = [0.5, 0.8, 0.9, 0.95]
    fig = make_subplots(rows=1, cols=len(channels), subplot_titles=[
        f"{ch}: below diagonal = overconfident" for ch in channels])
    for ci, ch in enumerate(channels, start=1):
        add_line(fig, [0, 1], [0, 1], color=PALETTE["truth"], dash="dash", width=1,
                 name="perfect" if ci == 1 else None, row=1, col=ci)
        for i, T in enumerate(Ts):
            cov = summary[str(T)][ch]["coverage_overall"]
            add_line(fig, levels, [cov[f"{lv:.2f}"] for lv in levels], color=color_for(i),
                     markers=True, name=f"T={T}" if ci == 1 else None, row=1, col=ci)
        fig.update_xaxes(title_text="nominal coverage", range=[0.4, 1], row=1, col=ci)
        fig.update_yaxes(title_text="empirical coverage", range=[0.2, 1], row=1, col=ci)
    apply_style(fig, subplots=True, legend_inside=False,
                width=560 * len(channels), height=520)
    save_vector(fig, out_dir / "plots" / "length_reliability")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="flow-matching *.pt (state_dict+ctor)")
    p.add_argument("--grid", default="40,60,100,140,180",
                   help="comma-separated observation lengths T")
    p.add_argument("--phi", type=float, default=0.95)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--mean-kind", choices=["flat", "smooth"], default="flat")
    p.add_argument("--lam0", type=float, default=120.0)
    p.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-post", type=int, default=1000)
    p.add_argument("--n-ode-steps", type=int, default=50)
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
    dump_config(out_dir, vars(args), extras={"grid": grid, "checkpoint": args.checkpoint})
    tr = training_range(args.checkpoint, args.train_range)
    plot_collapse(results, out_dir)
    for ch in ("L", "logI"):
        plot_summary_vs_T(summary, out_dir, ch, tr)
    plot_reliability(summary, out_dir)
    print(f"\nDone. Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
