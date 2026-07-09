"""Transformer-conditioned `(L, I) | D` autoregressive flow."""

from __future__ import annotations

from .autoregressive_li_flow import LIFlow
from .transformer_embedding_per_step import TransformerEpidemicEmbeddingPerStep


class TransformerLIFlow(LIFlow):
    """LIFlow with transformer detection encoder + latent-query cross-attention."""

    def __init__(self, d_model: int = 128, n_heads: int = 4,
                 n_encoder_layers: int = 3, n_cross_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 use_delay_bias: bool = True, gru_hidden: int = 128,
                 use_latent_self_attention: bool = False):
        embedding = TransformerEpidemicEmbeddingPerStep(
            d_model=d_model,
            n_heads=n_heads,
            n_encoder_layers=n_encoder_layers,
            n_cross_layers=n_cross_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_delay_bias=use_delay_bias,
            use_latent_self_attention=use_latent_self_attention,
        )
        super().__init__(gru_hidden=gru_hidden, embedding_net=embedding)
