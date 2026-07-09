"""One-off: overlay the saved 'true' Poisson I (data/raw/I_true_poisson.csv) on the model's
I posterior at the real CH observation, for an existing train_sbi_ou_li.py run.

Standalone — does NOT touch the pipeline. The run dir stores only the real-data L/R posteriors
(not I, and I is a separate target block, not derivable from L/R), so we re-sample
checkpoints/posterior.pkl at the reconstructed real D.

Run:  .venv/bin/python -m scripts.oneoff_plot_real_I
      .venv/bin/python -m scripts.oneoff_plot_real_I --run-dir results/<dir> --n-post 2000
"""
from __future__ import annotations

import argparse
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import scripts._common  # noqa: F401 — adds src/ to sys.path so the pickle can import the package
from scripts.train_sbi_ou import real_ch_observation
from sbi_bayesianreproductionnumber.simulator.constants import K_w, N_DYN


def _load_posterior_cpu_safe(path: Path):
    """Load a (CUDA-pickled) sbi posterior, mapping storages to CPU when no GPU is present."""
    if torch.cuda.is_available():
        with open(path, "rb") as f:
            return pickle.load(f)
    import torch.storage as _ts
    orig = _ts._load_from_bytes
    _ts._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu",
                                                weights_only=False)
    try:
        with open(path, "rb") as f:
            post = pickle.load(f)
    finally:
        _ts._load_from_bytes = orig
    try:
        post._device = "cpu"
    except Exception:
        pass
    return post


def load_true_poisson_I(path="data/raw/I_true_poisson.csv"):
    """Saved 'true' Poisson I, dynamic phase only, head-aligned + NaN-padded to N_DYN.

    Drops the first K_w seed infections so day j lines up with posterior I[:, j]; the trailing
    days beyond the truth window stay NaN (rendered as a gap), same convention as R_true.
    """
    I_full = pd.read_csv(path)["I"].to_numpy(dtype=float)
    I_dyn = I_full[K_w:]
    I_true = np.full(N_DYN, np.nan)
    I_true[:len(I_dyn)] = I_dyn
    return I_true


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="results/2026-06-27-1139-sbi-ou-li-smooth-4791941")
    p.add_argument("--n-post", type=int, default=2000)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.out) if args.out else run_dir / "plots" / "sbc_ou_I_real_with_true.png"

    post = _load_posterior_cpu_safe(run_dir / "checkpoints" / "posterior.pkl")

    D_real, label = real_ch_observation({})            # same loader the run used: CH csv -> STL
    x = D_real.unsqueeze(0) if D_real.dim() == 1 else D_real
    s = post.sample((args.n_post,), x=x.cpu(), show_progress_bars=False).cpu().numpy()
    real_I = np.expm1(s[:, N_DYN:]).clip(min=0.0)      # target is [L, log1p(I)] -> I block
    q10, q50, q90 = np.percentile(real_I, [10, 50, 90], axis=0)

    I_true = load_true_poisson_I()
    days = np.arange(N_DYN)
    mask = ~np.isnan(I_true)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(days, q10, q90, color="C4", alpha=0.3, label="post 10-90%")
    ax.plot(days, q50, color="C4", label="post median")
    ax.plot(days[mask], I_true[mask], color="C1", linewidth=2, label="true Poisson I")
    ax.set_xlabel("day")
    ax.set_ylabel("infections I")
    ax.set_title(f"Posterior over I at real D (CH {label}) + true Poisson I")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
