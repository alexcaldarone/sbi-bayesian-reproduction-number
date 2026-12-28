"""Tests for the epidemiological kernels (infectivity profile w, delay distribution m)."""

import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.kernels import (
    get_delay_distribution,
    get_infectivity_profile,
)


@pytest.mark.parametrize("K_w", [5, 12, 20])
def test_infectivity_profile_is_a_distribution(K_w):
    w = get_infectivity_profile(K_w)
    assert isinstance(w, torch.Tensor)
    assert w.dtype == torch.float32
    assert w.shape == (K_w,)
    assert (w >= 0).all()
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-6)


@pytest.mark.parametrize("K_m", [10, 28, 40])
def test_delay_distribution_is_a_distribution(K_m):
    m = get_delay_distribution(K_m)
    assert isinstance(m, torch.Tensor)
    assert m.dtype == torch.float32
    assert m.shape == (K_m,)
    assert (m >= 0).all()
    assert torch.isclose(m.sum(), torch.tensor(1.0), atol=1e-6)


def test_kernels_are_deterministic():
    assert torch.equal(get_infectivity_profile(12), get_infectivity_profile(12))
    assert torch.equal(get_delay_distribution(28), get_delay_distribution(28))


def test_defaults_match_paper_constants():
    from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w

    assert get_infectivity_profile().shape == (K_w,)
    assert get_delay_distribution().shape == (K_m,)
