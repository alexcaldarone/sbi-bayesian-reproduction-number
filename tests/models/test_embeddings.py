"""Shape/contract tests for the CNN+LSTM embedding front-ends."""

import torch

from sbi_bayesianreproductionnumber.models.sbi import (
    EpidemicEmbedding,
    EpidemicEmbeddingPerStep,
    InceptionBlock1d,
    TransformerEpidemicEmbeddingPerStep
)
from sbi_bayesianreproductionnumber.models.sbi.transformer_embedding import TransformerEpidemicEmbedding
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T as T_FULL

T = 30


def test_inception_block_out_channels_and_length_preserved():
    block = InceptionBlock1d(in_channels=1, out_per_branch=8)
    assert block.out_channels == 8 * 4  # default kernels (1, 3, 5, 7)
    x = torch.randn(2, 1, T)
    y = block(x)
    assert y.shape == (2, block.out_channels, T)  # length preserved by same-padding


def test_inception_block_custom_kernels():
    block = InceptionBlock1d(in_channels=3, out_per_branch=5, kernel_sizes=(3, 5))
    assert block.out_channels == 5 * 2
    assert block(torch.randn(1, 3, T)).shape == (1, 10, T)


def test_epidemic_embedding_batched_and_1d():
    emb = EpidemicEmbedding(summary_dim=8, cnn_branch_channels=4,
                            lstm_hidden=16, lstm_layers=1).eval()
    out = emb(torch.rand(2, T) * 10)
    assert out.shape == (2, 8)
    out1d = emb(torch.rand(T) * 10)        # 1-D input is treated as batch of 1
    assert out1d.shape == (1, 8)


def test_epidemic_embedding_determinism_in_eval():
    emb = EpidemicEmbedding(summary_dim=8, cnn_branch_channels=4,
                            lstm_hidden=16, lstm_layers=1).eval()
    D = torch.rand(3, T) * 10
    with torch.no_grad():
        assert torch.equal(emb(D), emb(D))


def test_epidemic_embedding_bidirectional_doubles_lstm_out_dim():
    bi = EpidemicEmbedding(lstm_hidden=16, bidirectional=True)
    uni = EpidemicEmbedding(lstm_hidden=16, bidirectional=False)
    assert bi.lstm_out_dim == 2 * 16
    assert uni.lstm_out_dim == 16


def test_epidemic_embedding_per_step_shape_and_padding():
    emb = EpidemicEmbeddingPerStep(lstm_hidden=8, lstm_layers=1).eval()
    with torch.no_grad():
        out = emb(torch.rand(2, T) * 10)
    assert out.shape == (2, N_DYN, emb.feature_dim)
    assert emb.feature_dim == 2 * 8
    # T < N_DYN: the padded tail repeats the last real timestep (index T-1)
    last_real = out[:, T - 1, :]
    assert torch.equal(out[:, T, :], last_real)
    assert torch.equal(out[:, N_DYN - 1, :], last_real)

def test_transformer_epidemic_embedding_per_step_shape_and_1d():
    emb = TransformerEpidemicEmbeddingPerStep(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        out = emb(torch.rand(2, T_FULL) * 10)
        out1d = emb(torch.rand(T_FULL) * 10)
    assert emb.feature_dim == 16
    assert out.shape == (2, N_DYN, 16)
    assert out1d.shape == (1, N_DYN, 16)
    assert torch.isfinite(out).all()


def test_transformer_epidemic_embedding_delay_bias_shape():
    emb = TransformerEpidemicEmbeddingPerStep(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    )
    assert emb._delay_bias.shape == (1, 1, N_DYN, T_FULL)


def test_transformer_epidemic_embedding_per_step_latent_self_attention_shape():
    emb = TransformerEpidemicEmbeddingPerStep(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        use_latent_self_attention=True,
    ).eval()
    with torch.no_grad():
        out = emb(torch.rand(2, T_FULL) * 10)
    assert emb.use_latent_self_attention is True
    assert len(emb.latent_self_layers) == 2
    assert out.shape == (2, N_DYN, 16)
    assert torch.isfinite(out).all()


def test_transformer_epidemic_embedding_summary_shape_and_1d():
    # single-vector transformer embedding: D (B, T) -> (B, summary_dim), drop-in for EpidemicEmbedding
    emb = TransformerEpidemicEmbedding(
        summary_dim=8,
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        out = emb(torch.rand(2, T_FULL) * 10)
        out1d = emb(torch.rand(T_FULL) * 10)
    assert emb.summary_dim == 8
    assert out.shape == (2, 8)
    assert out1d.shape == (1, 8)         # 1-D input is treated as batch of 1
    assert torch.isfinite(out).all()


def test_transformer_epidemic_embedding_summary_with_latent_self_attention_shape():
    emb = TransformerEpidemicEmbedding(
        summary_dim=8,
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        use_latent_self_attention=True,
    ).eval()
    with torch.no_grad():
        out = emb(torch.rand(2, T_FULL) * 10)
    assert emb.use_latent_self_attention is True
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()


def test_transformer_epidemic_embedding_multi_summary_tokens_shape():
    for k in (1, 4, 8):
        emb = TransformerEpidemicEmbedding(
            summary_dim=8,
            d_model=16,
            n_heads=4,
            n_encoder_layers=1,
            n_cross_layers=1,
            dim_feedforward=32,
            dropout=0.0,
            num_summary_tokens=k,
        ).eval()
        with torch.no_grad():
            out = emb(torch.rand(2, T_FULL) * 10)
        assert emb.num_summary_tokens == k
        assert emb.summary_query.shape == (1, k, 16)
        assert out.shape == (2, 8)
        assert torch.isfinite(out).all()


def test_transformer_epidemic_embedding_rejects_invalid_summary_token_count():
    try:
        TransformerEpidemicEmbedding(num_summary_tokens=0)
    except ValueError as exc:
        assert "num_summary_tokens" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_transformer_epidemic_embedding_determinism_in_eval():
    emb = TransformerEpidemicEmbeddingPerStep(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    ).eval()
    D = torch.zeros(2, T_FULL)
    with torch.no_grad():
        a = emb(D)
        b = emb(D)
    assert torch.equal(a, b)
    assert torch.isfinite(a).all()
