from __future__ import annotations

from unittest.mock import patch

import torch

from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior
from sbi_bayesianreproductionnumber.simulator.constants import K_m


def _model(**kwargs):
    return LIFlowMatchingPosterior(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_vector_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        **kwargs,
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


@torch.no_grad()
def test_fixed_parameter_state_dict_has_no_global_parameters():
    model = _model()
    assert not any("global" in name for name in model.state_dict())
    rebuilt = _model()
    rebuilt.load_state_dict(model.state_dict(), strict=True)


def test_inferred_parameter_modes_have_finite_losses_and_gradients():
    L, I, D, theta_mask, d_mask = _padded_batch()
    phi = torch.tensor([0.86, 0.97])
    sigma = torch.tensor([0.04, 0.20])
    for infer_phi, infer_sigma in ((True, False), (False, True), (True, True)):
        model = _model(infer_phi=infer_phi, infer_sigma=infer_sigma)
        model.fit_standardizer(
            L, I, theta_mask,
            phi=phi if infer_phi else None,
            sigma=sigma if infer_sigma else None,
        )
        terms = model.loss(
            L, I, D, theta_mask, d_mask,
            phi=phi if infer_phi else None,
            sigma=sigma if infer_sigma else None,
            return_terms=True,
        )
        assert set(terms) == {"trajectory", "global", "total"}
        assert all(torch.isfinite(value) for value in terms.values())
        terms["total"].backward()
        assert model.global_parameter_embedding.grad is not None
        assert torch.isfinite(model.global_parameter_embedding.grad).all()


@torch.no_grad()
def test_joint_samples_respect_parameter_support_and_shapes():
    model = _model(infer_phi=True, infer_sigma=True).eval()
    L, I, _, theta_mask, _ = _padded_batch()
    model.fit_standardizer(
        L, I, theta_mask,
        phi=torch.tensor([0.86, 0.97]),
        sigma=torch.tensor([0.04, 0.20]),
    )
    D = torch.rand(50) * 10
    samples = model.sample_joint(D, n_samples=5, n_steps=2, max_batch=2)
    assert samples.L.shape == (5, 50 + K_m - 1)
    assert samples.I.shape == samples.L.shape
    assert samples.phi.shape == (5,)
    assert samples.sigma.shape == (5,)
    assert ((samples.phi > model.phi_lo) & (samples.phi < model.phi_hi)).all()
    assert ((samples.sigma > model.sigma_lo) & (samples.sigma < model.sigma_hi)).all()


def test_global_support_transform_round_trip():
    model = _model(infer_phi=True, infer_sigma=True)
    phi = torch.tensor([0.81, 0.90, 0.98])
    sigma = torch.tensor([0.031, 0.08, 0.24])
    packed = model._pack_global_targets(phi=phi, sigma=sigma)
    recovered_phi, recovered_sigma = model._decode_global(packed)
    assert torch.allclose(recovered_phi, phi, atol=1e-6)
    assert torch.allclose(recovered_sigma, sigma, atol=1e-6)
