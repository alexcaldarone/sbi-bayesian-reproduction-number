"""Simulation study for the joint (L, I) flow — SBC + coverage for R AND infections.

Thin wrapper over the evaluation framework: it simulates OU (L, I, D) triples, trains the
`LIFlow`, then hands the held-out test set to `evaluation.Evaluator` for all metrics, SBC ranks,
per-time coverage and the standard recovery/coverage/rank figures. Two study-specific extras are
kept here: the headline I-posterior-over-independent-seeds plot and the real-CH-data panel.

Run as a module (so `scripts._common` resolves):
    .venv/bin/python -m scripts.sbc_LI_embedded [--n-train ... --device cuda ...]
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch

from scripts._common import make_results_dir, resolve_device, seed_all

from sbi_bayesianreproductionnumber.evaluation.datasets import EvalDataset, real_ch
from sbi_bayesianreproductionnumber.evaluation.plots import (
    make_model_figures,
    plot_real_recovery,
    plot_recovery_grid,
    savefig,
)
from sbi_bayesianreproductionnumber.evaluation.posteriors import FlowAdapter
from sbi_bayesianreproductionnumber.evaluation.runner import Evaluator
from sbi_bayesianreproductionnumber.models.sbi import LIFlow
from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve
from sbi_bayesianreproductionnumber.training.custom_loops import train_flow
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_I_D_batch

LEVELS = (0.5, 0.8, 0.9, 0.95)


def parse_args():
    p = argparse.ArgumentParser(description="SBC for joint (L, I) recovery (OU simulator).")
    p.add_argument("--n-train", type=int, default=10_000)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-post-samples", type=int, default=1000)
    p.add_argument("--n-test-shown", type=int, default=9)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--phi", type=float, default=0.9)
    p.add_argument("--sigma", type=float, default=0.01)
    p.add_argument("--mean-kind", default="smooth", choices=["flat", "smooth"])
    p.add_argument("--lam0", type=float, default=150.0)
    p.add_argument("--lstm-hidden", type=int, default=128)
    p.add_argument("--gru-hidden", type=int, default=128)
    p.add_argument("--n-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed-grid", default="0,1,2,3,4,5,6,7,8",
                   help="comma-separated seeds for the I-posterior-over-seeds plot")
    p.add_argument("--no-real-data", action="store_true")
    p.add_argument("--tag", default="")
    return p.parse_args()


def sample_LID_batch(n, seed, *, lam0, phi, sigma, mean_kind):
    """Draw n (L, I, D) triples from the OU latent simulator (returns torch float32)."""
    mu = prior_mean_curve(mean_kind, N_DYN)
    L, I, D = simulate_L_I_D_batch(
        torch.zeros(n, 2), lam0, seed=seed, log_every=0,
        latent="ou", latent_params={"phi": phi, "sigma": sigma, "mu": mu},
    )
    return L.float(), I.float(), D.float()


def plot_I_posterior_over_seeds(adapter, seeds, n_post, results_dir, *,
                                lam0, phi, sigma, mean_kind):
    """Headline plot: I posterior vs true I for several independent epidemics (one per seed)."""
    sI = np.empty((len(seeds), n_post, N_DYN), dtype=np.float32)
    truth = np.empty((len(seeds), N_DYN), dtype=np.float32)
    for k, sd in enumerate(seeds):
        _, I1, D1 = sample_LID_batch(1, sd, lam0=lam0, phi=phi, sigma=sigma,
                                     mean_kind=mean_kind)
        out = adapter.sample_paths_batch(D1, n_post)
        sI[k] = out["I"][0]
        truth[k] = I1[0].numpy()
    fig = plot_recovery_grid(sI, truth, idxs=np.arange(len(seeds)),
                             ylabel="infections $I$",
                             title="I posterior over independent seeds")
    savefig(fig, results_dir / "sbc_LI_I_posterior_over_seeds.png")
    import matplotlib.pyplot as plt
    plt.close(fig)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    seed_all(args.seed)
    results_dir = make_results_dir(suffix=args.tag or "sbc_LI")
    common = dict(lam0=args.lam0, phi=args.phi, sigma=args.sigma, mean_kind=args.mean_kind)

    print(f"Simulating {args.n_train} train + {args.n_test} test (L, I, D) triples "
          f"(OU phi={args.phi} sigma={args.sigma} mean={args.mean_kind}) ...")
    L_tr, I_tr, D_tr = sample_LID_batch(args.n_train, args.seed, **common)
    L_te, I_te, D_te = sample_LID_batch(args.n_test, args.seed + 1, **common)

    print(f"Training LIFlow on {device} ...")
    model = LIFlow(lstm_hidden=args.lstm_hidden, gru_hidden=args.gru_hidden).to(device)
    model = train_flow(model, (L_tr.to(device), I_tr.to(device)), D_tr.to(device),
                       n_epochs=args.n_epochs, lr=args.lr, batch=args.batch, device=device)

    # --- delegate all metrics + standard figures to the framework -------------------------
    adapter = FlowAdapter(model, device=device, kind="li_flow")
    test_set = EvalDataset(name="sbc_LI_ou_test", D=D_te, L=L_te, I=I_te)
    evaluator = Evaluator(levels=LEVELS, n_post=args.n_post_samples, seed=args.seed,
                          windows=(7, 14, K_m))
    print("Sampling held-out posteriors + computing SBC / coverage ...")
    result = evaluator.run(adapter, test_set, model_label="li_flow",
                           metrics=("point_summary", "per_time_coverage", "sbc",
                                    "window_summary", "crossing_lag"),
                           targets=("L", "R", "I", "log1p_I"))
    result.to_dir(results_dir)
    make_model_figures(result, test_set, results_dir, n_show=args.n_test_shown)

    # --- study-specific extras ------------------------------------------------------------
    plot_I_posterior_over_seeds(adapter, [int(s) for s in args.seed_grid.split(",") if s.strip()],
                                args.n_post_samples, results_dir, **common)
    if not args.no_real_data:
        try:
            ch = real_ch()
            samples = adapter.sample_paths_batch(ch.D, args.n_post_samples)
            rm = plot_real_recovery(samples, ch, results_dir, label="li_flow")
            print(f"real-CH metrics: {rm}")
        except Exception as exc:  # noqa: BLE001 - real-data panel is optional
            print(f"warning: skipping real-data panel ({exc})")

    ckpt = results_dir / "checkpoints" / "li_flow.pt"
    torch.save({"state_dict": model.state_dict(), "method": "li_flow",
                "ctor": {"lstm_hidden": args.lstm_hidden, "gru_hidden": args.gru_hidden}},
               ckpt)

    print("\n=== summary ===")
    for view in ("L", "I"):
        print(f"{view}: rmse={result.summary[f'{view}.rmse']:.3f}  "
              f"cov95={result.summary[f'{view}.mean_coverage_95']:.2f}  "
              f"SBC KS p={result.summary[f'{view}.sbc_ks_p']:.3g}")
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
