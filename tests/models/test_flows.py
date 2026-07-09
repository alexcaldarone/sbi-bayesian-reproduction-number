"""Shape/contract tests for the autoregressive Gaussian flows."""

import torch

from sbi_bayesianreproductionnumber.models.sbi import (
    AutoRegressiveFlow,
    LIFlow,
    LTauFlow,
    TransformerLISmootherFlow,
    TransformerLIFlow,
)
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN

T = 30


def _joint(batch):
    """A valid joint target [L, τ²] with a strictly-positive τ² column."""
    L = torch.randn(batch, N_DYN)
    tau2 = torch.rand(batch, 1) * 1e-2 + 1e-4
    return torch.cat([L, tau2], dim=1)


def test_base_gaussian_logprob_matches_normal():
    base = AutoRegressiveFlow(lstm_hidden=4)
    x = torch.randn(3, 5)
    mu = torch.randn(3, 5)
    log_sigma = torch.zeros(3, 5)  # sigma = 1
    expected = torch.distributions.Normal(mu, log_sigma.exp()).log_prob(x)
    assert torch.allclose(base._gaussian_logprob(x, mu, log_sigma), expected, atol=1e-6)


def test_li_flow_log_prob_and_sample_shapes():
    model = LIFlow(lstm_hidden=8, gru_hidden=8).eval()
    L = torch.randn(2, N_DYN)
    I = torch.rand(2, N_DYN) * 100
    D = torch.rand(2, T) * 10
    lp = model.log_prob(L, I, D)
    assert lp.shape == (2,)
    assert torch.isfinite(lp).all()

    L_s, I_s = model.sample(3, torch.rand(T) * 10)
    assert L_s.shape == (3, N_DYN)
    assert I_s.shape == (3, N_DYN)
    assert torch.isfinite(L_s).all()
    assert (I_s >= 0).all()


def test_li_flow_sample_is_seedable():
    model = LIFlow(lstm_hidden=8, gru_hidden=8).eval()
    D = torch.rand(T) * 10
    torch.manual_seed(0)
    La, Ia = model.sample(4, D)
    torch.manual_seed(0)
    Lb, Ib = model.sample(4, D)
    assert torch.equal(La, Lb)
    assert torch.equal(Ia, Ib)


def test_transformer_li_flow_log_prob_and_sample_shapes():
    model = TransformerLIFlow(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        gru_hidden=8,
    ).eval()
    L = torch.randn(2, N_DYN)
    I = torch.rand(2, N_DYN) * 100
    D = torch.rand(2, 100) * 10
    lp = model.log_prob(L, I, D)
    assert lp.shape == (2,)
    assert torch.isfinite(lp).all()

    L_s, I_s = model.sample(3, torch.rand(100) * 10)
    assert L_s.shape == (3, N_DYN)
    assert I_s.shape == (3, N_DYN)
    assert torch.isfinite(L_s).all()
    assert (I_s >= 0).all()


def test_transformer_li_flow_sample_is_seedable():
    model = TransformerLIFlow(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        gru_hidden=8,
    ).eval()
    D = torch.rand(100) * 10
    torch.manual_seed(0)
    La, Ia = model.sample(4, D)
    torch.manual_seed(0)
    Lb, Ib = model.sample(4, D)
    assert torch.equal(La, Lb)
    assert torch.equal(Ia, Ib)


def test_transformer_li_smoother_log_prob_and_sample_shapes():
    model = TransformerLISmootherFlow(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        gru_hidden=8,
        num_mixture_components=3,
    ).eval()
    L = torch.randn(2, N_DYN)
    I = torch.rand(2, N_DYN) * 100
    D = torch.rand(2, 100) * 10
    lp = model.log_prob(L, I, D)
    assert lp.shape == (2,)
    assert torch.isfinite(lp).all()

    L_s, I_s = model.sample(3, torch.rand(100) * 10)
    assert L_s.shape == (3, N_DYN)
    assert I_s.shape == (3, N_DYN)
    assert torch.isfinite(L_s).all()
    assert (I_s >= 0).all()


def test_transformer_li_smoother_sample_is_seedable():
    model = TransformerLISmootherFlow(
        d_model=16,
        n_heads=4,
        n_encoder_layers=1,
        n_cross_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        gru_hidden=8,
        num_mixture_components=3,
    ).eval()
    D = torch.rand(100) * 10
    torch.manual_seed(0)
    La, Ia = model.sample(4, D)
    torch.manual_seed(0)
    Lb, Ib = model.sample(4, D)
    assert torch.equal(La, Lb)
    assert torch.equal(Ia, Ib)


def test_l_tau_flow_log_prob_and_sample_shapes():
    model = LTauFlow(lstm_hidden=8, gru_hidden=8).eval()
    joint = _joint(2)
    D = torch.rand(2, T) * 10
    lp = model.log_prob(joint, D)
    assert lp.shape == (2,)
    assert torch.isfinite(lp).all()

    samples = model.sample(5, torch.rand(T) * 10)
    assert samples.shape == (5, N_DYN + 1)
    # τ² is modelled in log space -> sampled τ² is strictly positive.
    assert (samples[:, N_DYN] > 0).all()


def test_l_tau_flow_sample_is_seedable():
    model = LTauFlow(lstm_hidden=8, gru_hidden=8).eval()
    D = torch.rand(T) * 10
    torch.manual_seed(0)
    a = model.sample(4, D)
    torch.manual_seed(0)
    b = model.sample(4, D)
    assert torch.equal(a, b)
