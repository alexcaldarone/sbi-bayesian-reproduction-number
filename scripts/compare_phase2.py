"""Phase 2 evaluation: held-out (L, D) pairs from the simulated dataset; for each
test obs draw N L-trajectories from Variant A (sbi posterior) and Variant B
(autoregressive flow); compute per-timestep coverage + L-band plots.

Loads checkpoints from <results-dir>/checkpoints/{phase2_variant_a,phase2_variant_b}.pt.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from _common import (
    REPO_ROOT,
    dump_config,
    make_results_dir,
    resolve_device,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", required=True,
                   help="phase2 dataset directory")
    p.add_argument("--results-dir", default=None,
                   help="directory containing checkpoints/{phase2_variant_a,b}.pt")
    p.add_argument("--n-test", type=int, default=50)
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = resolve_device(args.device)
    results_dir = (Path(args.results_dir) if args.results_dir
                   else make_results_dir())
    (results_dir / "plots").mkdir(parents=True, exist_ok=True)

    from sbi_bayesianreproductionnumber.evaluation.plots import plot_L_band, savefig
    from sbi_bayesianreproductionnumber.evaluation.trajectory import coverage_per_t
    from sbi_bayesianreproductionnumber.models.sbi import AutoRegressiveLFlow
    from sbi_bayesianreproductionnumber.simulator.constants import N_DYN
    from sbi_bayesianreproductionnumber.simulator.io import load_simulated_dataset

    ds_path = Path(args.dataset_path)
    if not ds_path.is_absolute():
        ds_path = REPO_ROOT / ds_path
    ds = load_simulated_dataset(ds_path)
    assert ds["metadata"]["phase"] == "phase2", \
        f"expected phase2 dataset, got {ds['metadata']['phase']}"
    assert ds["L"] is not None

    # Held-out test pairs (last n_test).
    L_test = ds["L"][-args.n_test:]
    D_test = ds["D"][-args.n_test:].to(device)
    print(f"Held out {len(L_test)} test pairs from {ds_path}")

    ckpt_dir = results_dir / "checkpoints"
    A_path = ckpt_dir / "phase2_variant_a.pt"
    B_path = ckpt_dir / "phase2_variant_b.pt"

    samples_A = samples_B = None

    if A_path.exists():
        print(f"Loading Variant A: {A_path}")
        posterior_A = torch.load(A_path, weights_only=False)
        samples_A = np.zeros((args.n_test, args.n_samples, N_DYN), dtype=np.float32)
        for i in range(args.n_test):
            s = posterior_A.sample((args.n_samples,), x=D_test[i],
                                   show_progress_bars=False)
            samples_A[i] = s.detach().cpu().numpy()
            if (i + 1) % max(1, args.n_test // 5) == 0:
                print(f"  A {i+1}/{args.n_test}")
    else:
        print(f"WARNING: {A_path} not found, skipping Variant A")

    if B_path.exists():
        print(f"Loading Variant B: {B_path}")
        blob = torch.load(B_path, weights_only=False)
        ctor = blob.get("ctor", {})
        model_B = AutoRegressiveLFlow(**ctor).to(device)
        model_B.load_state_dict(blob["state_dict"])
        model_B.eval()
        samples_B = np.zeros((args.n_test, args.n_samples, N_DYN), dtype=np.float32)
        for i in range(args.n_test):
            s = model_B.sample(args.n_samples, D_test[i])
            samples_B[i] = s.cpu().numpy()
            if (i + 1) % max(1, args.n_test // 5) == 0:
                print(f"  B {i+1}/{args.n_test}")
    else:
        print(f"WARNING: {B_path} not found, skipping Variant B")

    # Per-t coverage table.
    rows = []
    cov_curves: dict[str, dict] = {}
    for label, samples in [("variant_a", samples_A), ("variant_b", samples_B)]:
        if samples is None:
            continue
        cov = coverage_per_t(samples, L_test, levels=(0.5, 0.9, 0.95))
        cov_curves[label] = cov
        for level, curve in cov.items():
            rows.append({"variant": label, "level": level,
                         "mean_coverage": float(curve.mean())})
            print(f"  {label}  nominal {level:.2f}  mean coverage = {curve.mean():.3f}")

    # Coverage-per-t plot overlay.
    if cov_curves:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
        for ax, level in zip(axes, (0.5, 0.9, 0.95)):
            for label, color in [("variant_a", "steelblue"),
                                 ("variant_b", "darkorange")]:
                if label not in cov_curves:
                    continue
                ax.plot(cov_curves[label][level], color=color, lw=2, label=label)
            ax.axhline(level, color="black", ls="--", lw=1, label=f"nominal {level}")
            ax.set_title(rf"per-$t$ coverage at {int(level*100)}%")
            ax.set_xlabel("paper day index")
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("empirical coverage")
        fig.tight_layout()
        savefig(fig, results_dir / "plots" / "phase2_coverage.png")
        plt.close(fig)

    # First three L-band trajectories per variant.
    for label, samples in [("variant_a", samples_A), ("variant_b", samples_B)]:
        if samples is None:
            continue
        color = "steelblue" if label == "variant_a" else "darkorange"
        for obs_idx in range(min(3, args.n_test)):
            fig, ax = plt.subplots(1, 1, figsize=(10, 3.5))
            plot_L_band(ax, samples[obs_idx],
                        color=color, label=f"{label} median + 95%",
                        L_true=L_test[obs_idx].cpu().numpy())
            ax.set_title(f"{label} — test obs {obs_idx}")
            ax.legend(fontsize=8)
            savefig(fig, results_dir / "plots"
                    / f"phase2_L_band_{label}__{obs_idx}.png")
            plt.close(fig)

    # Write metrics + config snapshot.
    if rows:
        metrics_path = results_dir / "metrics.csv"
        with metrics_path.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"Wrote {metrics_path}")
    dump_config(results_dir, {
        "name": "compare_phase2",
        "dataset_path": str(ds_path),
        "n_test": args.n_test,
        "n_samples": args.n_samples,
        "metadata": ds["metadata"],
    }, extras={"script": "compare_phase2.py"})
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
