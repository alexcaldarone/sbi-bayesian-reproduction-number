from __future__ import annotations

from unittest.mock import patch

import torch

from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
from sbi_bayesianreproductionnumber.simulator.constants import K_m


def _model():
    return LIFlowMatchingPosterior(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_vector_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    )


def _padded_batch():
    t1, t2 = 40, 70
    n1, n2 = t1 + K_m - 1, t2 + K_m - 1
    t_max, n_max = t2, n2
    D = torch.zeros(2, t_max)
    L = torch.zeros(2, n_max)
    I = torch.zeros(2, n_max)
    d_mask = torch.zeros(2, t_max, dtype=torch.bool)
    theta_mask = torch.zeros(2, n_max, dtype=torch.bool)

    D[0, :t1] = torch.rand(t1) * 10
    D[1, :t2] = torch.rand(t2) * 10
    L[0, :n1] = torch.randn(n1)
    L[1, :n2] = torch.randn(n2)
    I[0, :n1] = torch.rand(n1) * 100
    I[1, :n2] = torch.rand(n2) * 100
    d_mask[0, :t1] = True
    d_mask[1, :t2] = True
    theta_mask[0, :n1] = True
    theta_mask[1, :n2] = True
    return L, I, D, theta_mask, d_mask


def test_flow_matching_loss_handles_padded_variable_lengths():
    model = _model()
    L, I, D, theta_mask, d_mask = _padded_batch()
    model.fit_standardizer(L, I, theta_mask)
    loss = model.loss(L, I, D, theta_mask, d_mask)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_flow_matching_sample_length_follows_observation_length():
    model = _model().eval()
    short = torch.rand(40) * 10
    long = torch.rand(70) * 10
    L_short, I_short = model.sample(short, n_samples=3, n_steps=2)
    L_long, I_long = model.sample(long, n_samples=3, n_steps=2)

    assert L_short.shape == (3, 40 + K_m - 1)
    assert I_short.shape == (3, 40 + K_m - 1)
    assert L_long.shape == (3, 70 + K_m - 1)
    assert I_long.shape == (3, 70 + K_m - 1)
    assert torch.isfinite(L_short).all()
    assert torch.isfinite(I_short).all()
    assert torch.isfinite(L_long).all()
    assert torch.isfinite(I_long).all()
    assert (I_short >= 0).all()
    assert (I_long >= 0).all()


def test_flow_matching_standardizer_ignores_padded_tokens():
    model = _model()
    L, I, _, theta_mask, _ = _padded_batch()
    model.fit_standardizer(L, I, theta_mask)
    theta = torch.stack([L, torch.log1p(I)], dim=-1)
    valid = theta[theta_mask]
    assert torch.allclose(model.theta_mean, valid.mean(dim=0))
    assert torch.allclose(model.theta_std, valid.std(dim=0, unbiased=False).clamp_min(1e-4))


def test_cached_vector_field_matches_public_vector_field():
    model = _model().eval()
    D = (torch.rand(2, 12) * 10).float()
    d_mask = torch.ones_like(D, dtype=torch.bool)
    n_dyn = D.shape[1] + K_m - 1
    theta_mask = torch.ones(2, n_dyn, dtype=torch.bool)
    z = torch.randn(2, n_dyn, 2)
    s = torch.tensor([0.2, 0.8])

    direct = model.vector_field(s, z, D, theta_mask, d_mask)
    encoded = model.encode_d(D, d_mask)
    cached = model._vector_field_from_encoded(
        s, z, encoded, theta_mask, d_mask, model._lengths(d_mask)
    )
    assert torch.allclose(direct, cached, atol=1e-6, rtol=1e-6)


def test_sampling_encodes_detection_once_across_steps_and_chunks():
    model = _model().eval()
    D = torch.rand(12) * 10
    with patch.object(model, "encode_d", wraps=model.encode_d) as encode:
        L, I = model.sample(D, n_samples=5, n_steps=3, max_batch=2)
    assert encode.call_count == 1
    assert L.shape == I.shape == (5, 12 + K_m - 1)
