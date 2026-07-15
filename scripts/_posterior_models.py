"""Load frozen posterior models and sample (L, I) through one uniform interface.

Absorbs the three different ``.sample`` conventions so the scripted / intervention
experiments stay model-blind (fixed T=100, so every model returns the N_DYN grid):

  - ``flow_matching`` : ``LIFlowMatchingPosterior.sample(D, n, n_steps)`` -> (L, I)
  - ``discrete_nf``   : pickled sbi posterior, ``.sample((n,), x=D)`` -> 254-dim, split at N_DYN
  - ``ar_li``         : ``LIFlow.sample(n, D)`` -> (L, I)

Intended for the file-path scripts (``python scripts/experiment_scripted_intervention.py``).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

import _common  # noqa: F401  -- side effect: puts src/ on sys.path

from sbi_bayesianreproductionnumber.simulator.constants import N_DYN

# NB: model classes are imported lazily inside load_model (below) so this module
# imports cleanly on branches that lack a given model (e.g. master has no
# LIFlowMatchingPosterior). Each --model kind only needs its own class present.

MODEL_KINDS = ("flow_matching", "discrete_nf", "ar_li")


@dataclass
class LoadedModel:
    kind: str
    obj: object
    device: str = "cpu"
    n_steps: int = 50


def validate_training_config(
    checkpoint: str | Path,
    *,
    phi: float,
    sigma: float,
    mean_kind: str,
    lam0: float,
    observation: str = "poisson",
) -> dict:
    """Fail fast when a frozen checkpoint and evaluation simulator do not match."""
    checkpoint = Path(checkpoint)
    config_path = checkpoint.parent.parent / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"checkpoint training config is missing: {config_path}")
    config = json.loads(config_path.read_text())
    expected = {
        "phi": float(phi), "sigma": float(sigma), "mean_kind": mean_kind,
        "lam0": float(lam0), "observation": observation,
    }
    mismatches = []
    for key, value in expected.items():
        actual = config.get(key)
        equal = (np.isclose(float(actual), value) if isinstance(value, float) and actual is not None
                 else actual == value)
        if not equal:
            mismatches.append(f"{key}: trained={actual!r}, evaluation={value!r}")
    if mismatches:
        raise ValueError(f"checkpoint {checkpoint} is incompatible: " + "; ".join(mismatches))
    return config


def load_model(kind: str, ckpt_path: str, device: str = "cpu", *,
               n_steps: int = 50) -> LoadedModel:
    """Reconstruct a frozen posterior model from a checkpoint path."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}, got {kind!r}")
    if kind == "discrete_nf":
        # sbi posteriors are plain pickle files containing torch storages.  A
        # checkpoint trained on CUDA otherwise cannot be opened on a CPU-only
        # evaluation host because pickle delegates those storages to torch.load
        # without a map_location argument.
        original_torch_load = torch.load

        def mapped_torch_load(*args, **kwargs):
            kwargs.setdefault("map_location", device)
            return original_torch_load(*args, **kwargs)

        torch.load = mapped_torch_load
        try:
            with open(ckpt_path, "rb") as f:
                posterior = pickle.load(f)
        finally:
            torch.load = original_torch_load
        return LoadedModel(kind, posterior, device, n_steps)

    ckpt = torch.load(ckpt_path, map_location=device)
    ctor = ckpt.get("ctor", {})
    if kind == "flow_matching":
        from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
        model = LIFlowMatchingPosterior(**ctor)
    else:  # ar_li
        from sbi_bayesianreproductionnumber.models.sbi import LIFlow
        model = LIFlow(**ctor)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return LoadedModel(kind, model, device, n_steps)


@torch.no_grad()
def sample_LI(loaded: LoadedModel, D_test: torch.Tensor,
              n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw posterior (L, I) for each observation in ``D_test`` (n_test, T).

    Returns (L_samples, I_samples), each (n_test, n_samples, N_DYN) numpy.
    Assumes the observed length yields the N_DYN latent grid (T=100 experiments).
    """
    D_test = torch.as_tensor(D_test, dtype=torch.float32)
    if D_test.dim() == 1:
        D_test = D_test[None, :]
    n_test = D_test.shape[0]
    L_out = np.zeros((n_test, n_samples, N_DYN), dtype=np.float32)
    I_out = np.zeros((n_test, n_samples, N_DYN), dtype=np.float32)

    for i in range(n_test):
        D_i = D_test[i].to(loaded.device)
        if loaded.kind == "flow_matching":
            L_s, I_s = loaded.obj.sample(D_i, n_samples, n_steps=loaded.n_steps)
            L_s, I_s = L_s.cpu().numpy(), I_s.cpu().numpy()
        elif loaded.kind == "ar_li":
            L_s, I_s = loaded.obj.sample(n_samples, D_i)
            L_s, I_s = L_s.cpu().numpy(), I_s.cpu().numpy()
        else:  # discrete_nf
            s = loaded.obj.sample((n_samples,), x=D_i, show_progress_bars=False)
            s = s.cpu().numpy()
            L_s = s[:, :N_DYN]
            I_s = np.expm1(s[:, N_DYN:]).clip(min=0.0)
        L_out[i], I_out[i] = L_s, I_s
        if (i + 1) % max(1, n_test // 5) == 0:
            print(f"  posterior {i + 1}/{n_test}")
    return L_out, I_out
