"""Compare the joint vs factorized (L, τ²) estimators on a held-out dataset.

Loads a dataset (with L and τ²) plus a trained joint posterior (pickle) and/or a trained
factorized flow (state_dict), draws posterior L-paths for the first N test observations,
and reports per-timestep L coverage + a trajectory summary, with an L-band plot per model.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from _common import REPO_ROOT, load_yaml, make_results_dir, resolve_device  # noqa: F401


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


@torch.no_grad()
def _joint_L_samples(posterior, D, n_post, n_dyn):
    """(n_test, n_post, n_dyn) L draws from a pickled sbi posterior."""
    out = np.zeros((D.shape[0], n_post, n_dyn), dtype=np.float32)
    for i in range(D.shape[0]):
        s = posterior.sample((n_post,), x=D[i], show_progress_bars=False)
        out[i] = s[:, :n_dyn].cpu().numpy()
    return out


@torch.no_grad()
def _factorized_L_samples(flow, D, n_post, n_dyn, device):
    out = np.zeros((D.shape[0], n_post, n_dyn), dtype=np.float32)
    for i in range(D.shape[0]):
        s = flow.sample(n_post, D[i].to(device))
        out[i] = s[:, :n_dyn].cpu().numpy()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--joint-ckpt", default=None, help="pickled sbi posterior (train_joint.py)")
    p.add_argument("--factorized-ckpt", default=None,
                   help="flow {state_dict, ctor} (train_factorized.py)")
    p.add_argument("--n-test", type=int, default=50)
    p.add_argument("--n-post", type=int, default=500)
    p.add_argument("--device", default="auto")
    p.add_argument("--results-dir", default=None)
    args = p.parse_args()

    device = resolve_device(args.device)
    results_dir = Path(args.results_dir) if args.results_dir else make_results_dir(
        suffix="compare_models")

    from sbi_bayesianreproductionnumber.evaluation.metrics import trajectory_summary
    from sbi_bayesianreproductionnumber.evaluation.plots import plot_L_band, savefig
    from sbi_bayesianreproductionnumber.evaluation.trajectory import coverage_per_t
    from sbi_bayesianreproductionnumber.models.sbi import LTauFlow
    from sbi_bayesianreproductionnumber.simulator.constants import N_DYN
    from sbi_bayesianreproductionnumber.simulator.io import load_simulated_dataset

    ds = load_simulated_dataset(_resolve(args.dataset_path))
    assert ds["L"] is not None, "dataset missing L columns"
    L = ds["L"][: args.n_test]
    D = ds["D"][: args.n_test]
    print(f"Comparing on {len(L)} held-out observations (n_post={args.n_post})")

    samples = {}
    if args.joint_ckpt:
        with _resolve(args.joint_ckpt).open("rb") as f:
            posterior = pickle.load(f)
        samples["joint"] = _joint_L_samples(posterior, D, args.n_post, N_DYN)
    if args.factorized_ckpt:
        ckpt = torch.load(_resolve(args.factorized_ckpt), map_location=device)
        flow = LTauFlow(**ckpt["ctor"]).to(device)
        flow.load_state_dict(ckpt["state_dict"])
        flow.eval()
        samples["factorized"] = _factorized_L_samples(flow, D, args.n_post, N_DYN, device)

    if not samples:
        raise SystemExit("pass --joint-ckpt and/or --factorized-ckpt")

    for name, S in samples.items():
        cov = coverage_per_t(S, L)
        summ = trajectory_summary(L.cpu().numpy(), S)
        print(f"\n[{name}] trajectory summary: "
              + "  ".join(f"{k}={v:.3f}" for k, v in summ.items()))
        print(f"[{name}] mean per-t coverage: "
              + "  ".join(f"{lev}={arr.mean():.3f}" for lev, arr in cov.items()))

        fig, ax = plt.subplots(figsize=(7, 4))
        plot_L_band(ax, S[0], n_dyn=N_DYN, label=name, L_true=L[0].cpu().numpy())
        ax.legend(fontsize=8)
        ax.set_title(f"{name}: posterior L-band (obs 0)")
        savefig(fig, results_dir / "plots" / f"L_band_{name}.png")
        plt.close(fig)

    print(f"\nRun dir: {results_dir}")


if __name__ == "__main__":
    main()
