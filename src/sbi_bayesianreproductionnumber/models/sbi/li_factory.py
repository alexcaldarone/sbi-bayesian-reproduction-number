"""Factory helpers for `(L, I) | D` flows."""

from __future__ import annotations

from typing import Any

from .autoregressive_li_flow import LIFlow
from .transformer_li_flow import TransformerLIFlow
from .transformer_li_smoother import TransformerLISmootherFlow


def li_ctor_from_config(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return (method, ctor kwargs) for an LI flow training config."""
    method = cfg.get("method", "li_flow")
    if method == "li_flow":
        return method, {
            "lstm_hidden": int(cfg.get("lstm_hidden", 128)),
            "gru_hidden": int(cfg.get("gru_hidden", 128)),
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
        }
    if method == "li_transformer_smoother":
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
            "num_mixture_components": int(cfg.get("num_mixture_components", 5)),
            "decoder_layers": int(cfg.get("decoder_layers", 1)),
        }
    raise ValueError(f"unknown LI flow method: {method!r}")


def build_li_flow(method: str, ctor: dict[str, Any]):
    """Instantiate an LI flow from checkpoint/config method metadata."""
    if method == "li_flow":
        return LIFlow(**ctor)
    if method == "li_transformer_flow":
        return TransformerLIFlow(**ctor)
    if method == "li_transformer_smoother":
        return TransformerLISmootherFlow(**ctor)
    raise ValueError(f"unknown LI flow method: {method!r}")


__all__ = ["build_li_flow", "li_ctor_from_config"]
