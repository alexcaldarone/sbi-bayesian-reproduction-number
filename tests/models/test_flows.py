"""Shape/contract tests for the autoregressive Gaussian flows."""

import torch

from sbi_bayesianreproductionnumber.models.sbi import (
    AutoRegressiveLFlow,
    AutoRegressiveLIFlow,
    AutoRegressiveLTauFlow,
)
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN

T = 30


def test_l_flow_log_prob_and_sample_shapes():
    model = AutoRegressiveLFlow(lstm_hidden=8, gru_hidden=8).eval()
    L = torch.randn(2, N_DYN)
    D = torch.rand(2, T) * 10
    lp = model.log_prob(L, D)
    assert lp.shape == (2,)
    assert torch.isfinite(lp).all()

    samples = model.sample(3, torch.rand(T) * 10)
    assert samples.shape == (3, N_DYN)


def test_l_flow_sample_is_seedable():
    model = AutoRegressiveLFlow(lstm_hidden=8, gru_hidden=8).eval()
    D = torch.rand(T) * 10
    torch.manual_seed(0)
    a = model.sample(4, D)
    torch.manual_seed(0)
    b = model.sample(4, D)
    assert torch.equal(a, b)


def test_li_flow_log_prob_and_sample_shapes():
    model = AutoRegressiveLIFlow(lstm_hidden=8, gru_hidden=8).eval()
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
    model = AutoRegressiveLIFlow(lstm_hidden=8, gru_hidden=8).eval()
    D = torch.rand(T) * 10
    torch.manual_seed(0)
    La, Ia = model.sample(4, D)
    torch.manual_seed(0)
    Lb, Ib = model.sample(4, D)
    assert torch.equal(La, Lb)
    assert torch.equal(Ia, Ib)


def test_l_tau_flow_log_prob_and_sample_shapes():
    model = AutoRegressiveLTauFlow(lstm_hidden=8, gru_hidden=8).eval()
    joint = torch.randn(2, N_DYN + 1)
    D = torch.rand(2, T) * 10
    lp = model.log_prob(joint, D)
    assert lp.shape == (2,)
    assert torch.isfinite(lp).all()

    samples = model.sample(5, torch.rand(T) * 10)
    assert samples.shape == (5, N_DYN + 1)
    # tau is drawn once then broadcast: the tau column is constant across rows
    tau_col = samples[:, N_DYN]
    assert torch.allclose(tau_col, tau_col[0].expand_as(tau_col))
