"""Load frozen posterior models and sample (L, I) through one uniform interface.

Absorbs the different ``.sample`` conventions so experiments stay model-blind.
Legacy checkpoints default to T=100/N_DYN=127; rolling checkpoints carry their
own observation and latent geometry.

  - ``flow_matching`` : ``LIFlowMatchingPosterior.sample(D, n, n_steps)`` -> (L, I)
  - ``discrete_nf``   : pickled sbi posterior, ``.sample((n,), x=D)`` -> 254-dim, split at N_DYN
  - ``ar_li``         : ``LIFlow.sample(n, D)`` -> (L, I)
  - ``transformer_ar_li``: ``TransformerLIFlow.sample(n, D)`` -> (L, I)

Intended for the file-path scripts (``python scripts/experiment_scripted_intervention.py``).
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

try:
    from scripts import _common  # noqa: F401  -- side effect: puts src/ on sys.path
except ImportError:  # pragma: no cover - direct ``python scripts/...`` execution
    import _common  # type: ignore[no-redef]  # noqa: F401

from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T

# NB: model classes are imported lazily inside load_model (below) so this module
# imports cleanly on branches that lack a given model (e.g. master has no
# LIFlowMatchingPosterior). Each --model kind only needs its own class present.

MODEL_KINDS = ("flow_matching", "discrete_nf", "ar_li", "transformer_ar_li")


@dataclass
class LoadedModel:
    kind: str
    obj: object
    device: str = "cpu"
    n_steps: int = 50
    # ``observation_length == 0`` denotes a sequence-native checkpoint (the
    # variable-length flow-matching trainer does not serialize one fixed T).
    observation_length: int = T
    n_dyn: int = N_DYN
    k_m: int = K_m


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
        # Transformer-summary checkpoints created before geometry was made
        # configurable do not carry these three plain-Python attributes.  Their
        # values are nevertheless fixed by the serialized positional embeddings,
        # so restoring them changes no weights or computations.
        embedding = getattr(getattr(posterior, "posterior_estimator", None), "net", None)
        embedding = getattr(embedding, "_embedding_net", None)
        per_step = getattr(embedding, "per_step", None)
        if per_step is not None and not hasattr(per_step, "observation_length"):
            per_step.observation_length = int(per_step.d_pos_embedding.num_embeddings)
            per_step.n_dyn = int(per_step.latent_pos_embedding.num_embeddings)
            per_step.k_m = per_step.n_dyn - per_step.observation_length + 1
        sidecar_path = Path(ckpt_path).with_suffix(".json")
        sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.exists() else {}
        return LoadedModel(
            kind,
            posterior,
            device,
            n_steps,
            int(sidecar.get("observation_length", T)),
            int(sidecar.get("n_dyn", N_DYN)),
            int(sidecar.get("k_m", K_m)),
        )

    # Some cluster runs were saved with the accelerator label ``auto``.  That
    # label is not a standard torch device tag and older torch versions reject
    # it before applying ``map_location``.  Loading storages on CPU first is
    # portable; the reconstructed module is moved to the requested device below.
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
    except RuntimeError as error:
        if "tagged with auto" not in str(error):
            raise
        ckpt = torch.load(ckpt_path, map_location=lambda storage, location: storage)
    ctor = ckpt.get("ctor", {})
    if kind == "flow_matching":
        from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
        model = LIFlowMatchingPosterior(**ctor)
    else:
        from sbi_bayesianreproductionnumber.models.sbi.li_factory import build_li_flow
        method = ckpt.get(
            "method",
            "li_transformer_flow" if kind == "transformer_ar_li" else "li_flow",
        )
        model = build_li_flow(method, ctor)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    # The rolling trainer stores geometry explicitly.  The standalone
    # variable-length flow-matching trainer intentionally does not; preserve
    # that distinction so an evaluator can pass T=100 and T=140 to the same
    # checkpoint.
    variable_length = kind == "flow_matching" and "observation_length" not in ckpt
    return LoadedModel(
        kind,
        model,
        device,
        n_steps,
        0 if variable_length else int(ckpt.get("observation_length", T)),
        0 if variable_length else int(ckpt.get("n_dyn", ctor.get("n_dyn", N_DYN))),
        int(ctor.get("k_m", K_m)),
    )


@torch.no_grad()
def sample_one_LI(
    loaded: LoadedModel, D: torch.Tensor, n_samples: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one fixed-window posterior through the normalized model interface."""
    D = torch.as_tensor(D, dtype=torch.float32, device=loaded.device)
    if D.dim() != 1 or (
        loaded.observation_length > 0 and D.numel() != loaded.observation_length
    ):
        raise ValueError(
            f"expected one D window of length {loaded.observation_length or 'any'}, "
            f"got {tuple(D.shape)}"
        )
    if loaded.kind == "flow_matching":
        L_s, I_s = loaded.obj.sample(
            D, n_samples, n_steps=loaded.n_steps, max_batch=128
        )
    elif loaded.kind in {"ar_li", "transformer_ar_li"}:
        L_s, I_s = loaded.obj.sample(n_samples, D)
    else:
        samples = loaded.obj.sample((n_samples,), x=D, show_progress_bars=False)
        L_s = samples[:, :loaded.n_dyn]
        I_s = torch.expm1(samples[:, loaded.n_dyn:]).clamp(min=0.0)
    return L_s.detach().cpu(), I_s.detach().cpu()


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
    # Sequence-native checkpoints determine N_DYN from each supplied D.  The
    # current helper accepts a batch only when all paths have equal length;
    # variable-length experiments naturally group calls by T.
    variable_length = loaded.observation_length == 0
    if variable_length:
        expected_dyn = int(D_test.shape[1]) + loaded.k_m - 1
    else:
        expected_dyn = loaded.n_dyn
    L_out = np.zeros((n_test, n_samples, expected_dyn), dtype=np.float32)
    I_out = np.zeros((n_test, n_samples, expected_dyn), dtype=np.float32)

    for i in range(n_test):
        L_s, I_s = sample_one_LI(loaded, D_test[i], n_samples)
        L_out[i], I_out[i] = L_s.numpy(), I_s.numpy()
        if (i + 1) % max(1, n_test // 5) == 0:
            print(f"  posterior {i + 1}/{n_test}")
    return L_out, I_out
