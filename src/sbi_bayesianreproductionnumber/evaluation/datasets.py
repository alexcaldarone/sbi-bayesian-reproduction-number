"""Frozen evaluation datasets — every model is scored on the *same* held-out data.

An :class:`EvalDataset` bundles the observed windows ``D`` with whatever ground truth is
available (``L``, ``I``, ``theta = [τ², log_R0]``). The recommended workflow is to generate a
test set **once** with ``scripts/simulate_dataset.py`` (it writes ``epidemics.csv`` +
``metadata.json``) and reference that directory — so model A and model B are compared on
identical trajectories, which is what makes the paired statistical comparison valid.

``real_ch`` builds a one-row dataset from the smoothed Swiss COVID window plus the
MCMC-calibrated ``R_true`` reference, for qualitative real-data recovery plots. Real data has a
single trajectory and a cropped reference, so it is used for plots/point comparisons rather than
SBC / coverage (which need many ground-truth draws).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class EvalDataset:
    """A held-out evaluation set: observations ``D`` plus available ground truth."""

    name: str
    D: torch.Tensor                       # (N, T)
    L: torch.Tensor | None = None         # (N, N_DYN)
    I: torch.Tensor | None = None         # (N, N_DYN)
    theta: torch.Tensor | None = None     # (N, 2) -> [τ², log_R0]
    lam0_seed: float | None = None
    metadata: dict = field(default_factory=dict)
    # real-data reference (set only by `real_ch`): R_true / I_true cropped to a window
    R_true: np.ndarray | None = None
    I_true: np.ndarray | None = None
    is_real: bool = False

    def __len__(self) -> int:
        return self.D.shape[0]

    @property
    def available_truth(self) -> set[str]:
        """Which target views have ground truth available on this dataset."""
        avail: set[str] = set()
        if self.L is not None:
            avail |= {"L", "R"}
        if self.I is not None:
            avail |= {"I", "log1p_I"}
        if self.theta is not None:
            avail.add("tau2")
        return avail

    # numpy accessors (metrics operate on numpy)
    @property
    def L_np(self):
        return None if self.L is None else self.L.cpu().numpy()

    @property
    def I_np(self):
        return None if self.I is None else self.I.cpu().numpy()

    @property
    def theta_np(self):
        return None if self.theta is None else self.theta.cpu().numpy()

    @property
    def D_np(self):
        return self.D.cpu().numpy()


def from_simulated_dir(path, *, max_n: int | None = None, name: str | None = None
                       ) -> EvalDataset:
    """Load a dataset directory written by ``scripts/simulate_dataset.py``.

    ``max_n`` truncates to the first ``max_n`` rows (useful for smoke runs).
    """
    from ..simulator.io import load_simulated_dataset

    path = Path(path)
    ds = load_simulated_dataset(path)
    sl = slice(None) if max_n is None else slice(0, max_n)
    L = ds["L"][sl] if ds["L"] is not None else None
    I = ds["I"][sl] if ds["I"] is not None else None
    theta = ds["theta"][sl] if ds["theta"] is not None else None
    return EvalDataset(
        name=name or ds["metadata"].get("name", path.name),
        D=ds["D"][sl],
        L=L, I=I, theta=theta,
        lam0_seed=ds["lam0_seed"],
        metadata=ds["metadata"],
    )


def real_ch(*, csv_path=None, window_start=None, T: int | None = None,
            r_true_path=None, i_true_path=None, name: str = "real_ch") -> EvalDataset:
    """Build the smoothed real Swiss-COVID window with its MCMC ``R_true`` reference.

    Mirrors the real-data loading in ``scripts/sbc_LI_embedded.py`` but returns data only
    (no plotting). ``R_true`` / ``I_true`` are the cropped reference curves; ``D`` is the
    STL-smoothed length-``T`` window (shape ``(1, T)``).
    """
    import datetime
    import json

    import pandas as pd

    from ..simulator.constants import K_w, T as T_DEFAULT
    from ..simulator.data import load_ch_window, stl_smooth

    repo_root = Path(__file__).resolve().parents[3]
    csv_path = Path(csv_path) if csv_path else repo_root / "data" / "raw" / "COVID19Cases_geoRegion_July14.csv"
    r_true_path = Path(r_true_path) if r_true_path else repo_root / "data" / "raw" / "R_true_cache.json"
    i_true_path = Path(i_true_path) if i_true_path else repo_root / "data" / "raw" / "I_true_poisson.csv"
    T = T or T_DEFAULT
    window_start = window_start or datetime.date(2020, 8, 31)
    if isinstance(window_start, str):
        window_start = datetime.date.fromisoformat(window_start)

    ch_raw = load_ch_window(csv_path, window_start=window_start, T=T)
    D_smoothed, method_label = stl_smooth(ch_raw)
    D = D_smoothed.float().unsqueeze(0)                            # (1, T)

    R_true = I_true = None
    if r_true_path.exists():
        with r_true_path.open() as f:
            R_true = np.asarray(json.load(f)["R.true"], dtype=np.float32)
    if i_true_path.exists():
        i_df = pd.read_csv(i_true_path)
        if "I" in i_df:
            I_true = i_df["I"].to_numpy(dtype=np.float32)[K_w:]

    return EvalDataset(
        name=name, D=D,
        metadata={"smoothing": method_label, "window_start": str(window_start), "T": T},
        R_true=R_true, I_true=I_true, is_real=True,
    )


__all__ = ["EvalDataset", "from_simulated_dir", "real_ch"]
