"""Uniform posterior adapter — load any trained model and sample latent paths the same way.

Every evaluable model (the autoregressive flows, the joint ``(L, τ²)`` flow, a pickled ``sbi``
posterior) is wrapped in a :class:`PosteriorAdapter` exposing a single seam::

    adapter.targets                      # subset of {"L", "I", "tau2"} the model produces
    adapter.sample_paths(D, n)           # one observation D (T,) -> {target: np.ndarray}
    adapter.sample_paths_batch(D, n)     # batch D (N, T)         -> {target: np.ndarray}

For ``L``/``I`` the per-observation arrays are ``(n, N_DYN)`` (batched: ``(N, n, N_DYN)``); for
``tau2`` they are ``(n,)`` (batched: ``(N, n)``).

``load_posterior`` sniffs the checkpoint format:

* a pickled ``sbi`` posterior object (has ``.sample``)            -> :class:`SbiPosteriorAdapter`
* a torch ``{state_dict, ctor[, method]}`` flow checkpoint        -> :class:`FlowAdapter`

When a checkpoint carries no ``method`` (the format ``train_li.py`` writes on ``master``) the
model class is inferred from the ``state_dict`` keys: ``i_head.*`` -> ``LIFlow``,
``tau_head.*`` -> ``LTauFlow``. The transformer flow (``method="li_transformer_flow"``) is
imported lazily, so this module also works on branches where it is not yet present.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import torch

from ..simulator.constants import N_DYN


class PosteriorAdapter:
    """Base class. Subclasses implement ``sample_paths`` and declare ``targets``."""

    #: subset of {"L", "I", "tau2"} the wrapped model can produce.
    targets: set[str] = set()
    #: short identifier of the underlying model (e.g. "li_flow", "sbi_joint").
    kind: str = "unknown"

    def sample_paths(self, D: torch.Tensor, n: int) -> dict[str, np.ndarray]:
        raise NotImplementedError

    @torch.no_grad()
    def sample_paths_batch(self, D_batch: torch.Tensor, n: int) -> dict[str, np.ndarray]:
        """Stack ``sample_paths`` over the rows of ``D_batch`` (N, T)."""
        if D_batch.dim() == 1:
            D_batch = D_batch.unsqueeze(0)
        per_obs = [self.sample_paths(D_batch[i], n) for i in range(D_batch.shape[0])]
        return {k: np.stack([o[k] for o in per_obs], axis=0) for k in self.targets}


class FlowAdapter(PosteriorAdapter):
    """Wraps an ``(L, I) | D`` autoregressive flow (``LIFlow`` / ``TransformerLIFlow``)."""

    targets = {"L", "I"}

    def __init__(self, model, *, device: str = "cpu", kind: str = "li_flow"):
        self.model = model.to(device).eval()
        self.device = device
        self.kind = kind

    @torch.no_grad()
    def sample_paths(self, D: torch.Tensor, n: int) -> dict[str, np.ndarray]:
        L, I = self.model.sample(n, D.to(self.device))
        return {"L": L.cpu().numpy().astype(np.float32),
                "I": I.cpu().numpy().astype(np.float32)}


class LTauFlowAdapter(PosteriorAdapter):
    """Wraps the joint ``(L, τ²) | D`` flow; ``sample`` returns ``[L_0..L_{N_DYN-1}, τ²]``."""

    targets = {"L", "tau2"}

    def __init__(self, model, *, device: str = "cpu", n_dyn: int = N_DYN):
        self.model = model.to(device).eval()
        self.device = device
        self.n_dyn = n_dyn
        self.kind = "ltau_flow"

    @torch.no_grad()
    def sample_paths(self, D: torch.Tensor, n: int) -> dict[str, np.ndarray]:
        s = self.model.sample(n, D.to(self.device)).cpu().numpy()
        return {"L": s[:, :self.n_dyn].astype(np.float32),
                "tau2": np.clip(s[:, self.n_dyn], 0.0, None).astype(np.float32)}


class SbiPosteriorAdapter(PosteriorAdapter):
    """Wraps a pickled ``sbi`` posterior over the joint ``[L_0..L_{N_DYN-1}, τ²]`` target."""

    targets = {"L", "tau2"}

    def __init__(self, posterior, *, device: str = "cpu", n_dyn: int = N_DYN):
        self.posterior = posterior
        self.device = device
        self.n_dyn = n_dyn
        self.kind = "sbi_joint"

    @torch.no_grad()
    def sample_paths(self, D: torch.Tensor, n: int) -> dict[str, np.ndarray]:
        s = self.posterior.sample((n,), x=D.to(self.device), show_progress_bars=False)
        s = s.cpu().numpy()
        return {"L": s[:, :self.n_dyn].astype(np.float32),
                "tau2": np.clip(s[:, self.n_dyn], 0.0, None).astype(np.float32)}


# --------------------------------------------------------------------------- construction


def _build_flow(method: str, ctor: dict):
    """Instantiate a flow from a (method, ctor) pair, importing the transformer lazily."""
    from ..models.sbi import LIFlow, LTauFlow
    if method in ("li_flow", "li"):
        return LIFlow(**ctor), FlowAdapter, {"kind": "li_flow"}
    if method in ("ltau_flow", "ltau", "factorized"):
        return LTauFlow(**ctor), LTauFlowAdapter, {}
    if method in ("li_transformer_flow", "transformer"):
        try:
            from ..models.sbi import TransformerLIFlow
        except ImportError as exc:  # pragma: no cover - depends on branch
            raise ImportError(
                "checkpoint requests 'li_transformer_flow' but TransformerLIFlow is not "
                "available on this branch; merge the transformer model first."
            ) from exc
        return TransformerLIFlow(**ctor), FlowAdapter, {"kind": "li_transformer_flow"}
    raise ValueError(f"unknown flow method: {method!r}")


def _remap_legacy_keys(state_dict: dict) -> dict:
    """Rename pre-refactor flow keys to the current layout.

    Older checkpoints stored the per-step embedding's conv/LSTM directly on ``embedding.*``
    (``embedding.block1`` / ``block2`` / ``lstm``); these were later nested under
    ``embedding.encoder.*``. The tensors are identical, so a prefix rename is enough.
    """
    return {re.sub(r"^embedding\.(?!encoder\.)", "embedding.encoder.", k): v
            for k, v in state_dict.items()}


def _load_state_dict_compat(model, state_dict: dict) -> None:
    """Load a flow state_dict, falling back to legacy-key remapping on a strict mismatch."""
    try:
        model.load_state_dict(state_dict)
        return
    except RuntimeError:
        remapped = _remap_legacy_keys(state_dict)
        if remapped.keys() == state_dict.keys():
            raise                                            # nothing to remap -> original error
        model.load_state_dict(remapped)                      # propagate if it still mismatches


def _sniff_method(state_dict: dict) -> str:
    """Infer the flow class from its parameter names (checkpoints w/o a 'method' key)."""
    keys = list(state_dict)
    if any(k.startswith("i_head") for k in keys):
        return "li_flow"
    if any(k.startswith("tau_head") for k in keys):
        return "ltau_flow"
    raise ValueError(
        "cannot infer model type from state_dict; add a 'method' key to the checkpoint. "
        f"keys seen: {keys[:6]}..."
    )


def _looks_like_pickle(path: Path) -> bool:
    return path.suffix.lower() in {".pkl", ".pickle"}


def load_posterior(path, *, kind: str = "auto", device: str = "cpu") -> PosteriorAdapter:
    """Load a checkpoint and return the matching :class:`PosteriorAdapter`.

    ``kind`` is usually ``"auto"``; pass ``"sbi"`` to force unpickling an ``sbi`` posterior,
    or a method string (``"li_flow"``, ``"li_transformer_flow"``, ``"ltau_flow"``) to override
    the inferred flow class.
    """
    path = Path(path)

    if kind == "sbi" or (kind == "auto" and _looks_like_pickle(path)):
        with path.open("rb") as f:
            posterior = pickle.load(f)
        return SbiPosteriorAdapter(posterior, device=device)

    obj = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(obj, dict) or "state_dict" not in obj:
        # a torch-pickled posterior object (rather than a flow checkpoint dict)
        return SbiPosteriorAdapter(obj, device=device)

    method = kind if kind not in ("auto",) else (
        obj.get("method") or obj.get("model") or _sniff_method(obj["state_dict"]))
    ctor = obj.get("ctor", {})
    model, adapter_cls, extra = _build_flow(method, ctor)
    _load_state_dict_compat(model, obj["state_dict"])
    return adapter_cls(model, device=device, **extra)


__all__ = [
    "PosteriorAdapter",
    "FlowAdapter",
    "LTauFlowAdapter",
    "SbiPosteriorAdapter",
    "load_posterior",
]
