from __future__ import annotations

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


def _simformer_model():
    return LIFlowMatchingPosterior(
        d_model=8,
        n_heads=2,
        n_encoder_layers=1,
        n_vector_layers=0,
        dim_feedforward=16,
        dropout=0.0,
        architecture="simformer",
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


def test_simformer_loss_handles_padded_variable_lengths_and_backpropagates():
    torch.manual_seed(0)
    model = _simformer_model()
    L, I, D, theta_mask, d_mask = _padded_batch()
    model.fit_standardizer(L, I, theta_mask, D=D, d_mask=d_mask)
    loss = model.loss(L, I, D, theta_mask, d_mask)
    loss.backward()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_simformer_standardizer_ignores_padded_tokens():
    model = _simformer_model()
    L, I, D, theta_mask, d_mask = _padded_batch()
    L[~theta_mask] = 1e6
    I[~theta_mask] = 1e6
    D[~d_mask] = 1e6
    model.fit_standardizer(L, I, theta_mask, D=D, d_mask=d_mask)

    expected_mean = torch.stack([
        L[theta_mask].mean(),
        torch.log1p(I[theta_mask]).mean(),
        torch.log1p(D[d_mask]).mean(),
    ])
    expected_std = torch.stack([
        L[theta_mask].std(unbiased=False),
        torch.log1p(I[theta_mask]).std(unbiased=False),
        torch.log1p(D[d_mask]).std(unbiased=False),
    ]).clamp_min(1e-4)
    assert torch.allclose(model.joint_mean, expected_mean)
    assert torch.allclose(model.joint_std, expected_std)


def test_simformer_condition_mask_modes_have_expected_semantics():
    model = _simformer_model()
    L, I, D, theta_mask, d_mask = _padded_batch()
    values, availability, _ = model._pack_joint(
        L[:1].expand(5, -1),
        I[:1].expand(5, -1),
        D[:1].expand(5, -1),
        theta_mask[:1].expand(5, -1),
        d_mask[:1].expand(5, -1),
    )
    del values
    condition = model._sample_condition_mask(
        availability, modes=torch.arange(5)
    )

    assert not condition[0].any()  # joint
    assert not condition[1, :, :2].any()  # posterior: D only
    assert torch.equal(condition[1, :, 2], availability[1, :, 2])
    assert torch.equal(condition[2, :, :2], availability[2, :, :2])
    assert not condition[2, :, 2].any()  # likelihood: L/I only
    assert (availability & ~condition).flatten(1).any(dim=1).all()
    assert not (condition & ~availability).any()


def test_simformer_padding_values_do_not_change_valid_vector_field():
    torch.manual_seed(1)
    model = _simformer_model().eval()
    L, I, D, theta_mask, d_mask = _padded_batch()
    model.fit_standardizer(L, I, theta_mask, D=D, d_mask=d_mask)
    values, availability, day_mask = model._pack_joint(
        L, I, D, theta_mask, d_mask
    )
    standardized = model._standardize_joint(values, availability)
    condition = model._sample_condition_mask(
        availability, modes=torch.ones(2, dtype=torch.long)
    )
    velocity = model._joint_vector_field(
        torch.tensor([0.4, 0.4]), standardized, condition, availability, day_mask
    )

    L_changed, I_changed, D_changed = L.clone(), I.clone(), D.clone()
    L_changed[~theta_mask] = 12345.0
    I_changed[~theta_mask] = 12345.0
    D_changed[~d_mask] = 12345.0
    changed, changed_availability, changed_day_mask = model._pack_joint(
        L_changed, I_changed, D_changed, theta_mask, d_mask
    )
    changed = model._standardize_joint(changed, changed_availability)
    changed_velocity = model._joint_vector_field(
        torch.tensor([0.4, 0.4]), changed, condition,
        changed_availability, changed_day_mask,
    )
    assert torch.allclose(velocity[availability], changed_velocity[availability])


def test_simformer_sample_supports_short_and_year_long_series():
    torch.manual_seed(2)
    model = _simformer_model().eval()
    for T in (42, 365):
        D = torch.rand(T) * 10
        L, I = model.sample(D, n_samples=1, n_steps=1)
        assert L.shape == (1, T + K_m - 1)
        assert I.shape == (1, T + K_m - 1)
        assert torch.isfinite(L).all()
        assert torch.isfinite(I).all()
        assert (I >= 0).all()


def test_simformer_partial_conditional_clamps_observed_values():
    torch.manual_seed(3)
    model = _simformer_model().eval()
    T = 8
    n_dyn = T + K_m - 1
    D = torch.arange(T, dtype=torch.float32)
    L = torch.linspace(-0.2, 0.2, n_dyn)
    I = torch.arange(n_dyn, dtype=torch.float32) + 1.0
    d_mask = torch.arange(T) % 2 == 0
    l_mask = torch.arange(n_dyn) % 3 == 0
    i_mask = torch.arange(n_dyn) % 4 == 0

    L_draws, I_draws, D_draws = model.sample_conditional(
        3,
        D=D,
        L=L,
        I=I,
        d_condition_mask=d_mask,
        l_condition_mask=l_mask,
        i_condition_mask=i_mask,
        n_steps=2,
        max_batch=2,
    )
    assert L_draws.shape == (3, n_dyn)
    assert I_draws.shape == (3, n_dyn)
    assert D_draws.shape == (3, T)
    assert torch.allclose(L_draws[:, l_mask], L[l_mask].expand(3, -1))
    assert torch.allclose(I_draws[:, i_mask], I[i_mask].expand(3, -1))
    assert torch.allclose(D_draws[:, d_mask], D[d_mask].expand(3, -1))


def test_architecture_checkpoint_round_trip_and_split_compatibility():
    split = _model()
    rebuilt_split = _model()
    rebuilt_split.load_state_dict(split.state_dict(), strict=True)

    simformer = _simformer_model()
    rebuilt_simformer = _simformer_model()
    rebuilt_simformer.load_state_dict(simformer.state_dict(), strict=True)
    assert rebuilt_split.architecture == "split"
    assert rebuilt_simformer.architecture == "simformer"
