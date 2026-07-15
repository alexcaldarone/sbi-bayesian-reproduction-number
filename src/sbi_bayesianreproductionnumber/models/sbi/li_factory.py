"""Factory helpers for `(L, I) | D` flows."""

from __future__ import annotations

from typing import Any

from ...simulator.constants import K_m, N_DYN, T
from .autoregressive_li_flow import LIFlow
from .transformer_li_flow import TransformerLIFlow


def li_ctor_from_config(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return (method, ctor kwargs) for an LI flow training config."""
    method = cfg.get("method", "li_flow")
    if method == "li_flow":
        return method, {
            "lstm_hidden": int(cfg.get("lstm_hidden", 128)),
            "gru_hidden": int(cfg.get("gru_hidden", 128)),
            "n_dyn": int(cfg.get("n_dyn", N_DYN)),
        }
    if method == "li_transformer_flow":
        return method, {
            "d_model": int(cfg.get("d_model", 128)),
            "n_heads": int(cfg.get("n_heads", 4)),
            "n_encoder_layers": int(cfg.get("n_encoder_layers", 3)),
            "n_cross_layers": int(cfg.get("n_cross_layers", 2)),
            "dim_feedforward": int(cfg.get("dim_feedforward", 256)),
            "dropout": float(cfg.get("dropout", 0.1)),
            "use_delay_bias": bool(cfg.get("use_delay_bias", True)),
            "gru_hidden": int(cfg.get("gru_hidden", 128)),
            "use_latent_self_attention": bool(cfg.get("use_latent_self_attention", False)),
            "observation_length": int(cfg.get("observation_length", T)),
            "k_m": int(cfg.get("k_m", K_m)),
            "n_dyn": int(cfg.get("n_dyn", N_DYN)),
        }
    raise ValueError(f"unknown LI flow method: {method!r}")


def build_li_flow(method: str, ctor: dict[str, Any]):
    """Instantiate an LI flow from checkpoint/config method metadata."""
    if method == "li_flow":
        return LIFlow(**ctor)
    if method == "li_transformer_flow":
        return TransformerLIFlow(**ctor)
    raise ValueError(f"unknown LI flow method: {method!r}")


__all__ = ["build_li_flow", "li_ctor_from_config"]
