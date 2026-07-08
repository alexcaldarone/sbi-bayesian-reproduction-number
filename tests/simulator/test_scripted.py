import numpy as np
import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T
from sbi_bayesianreproductionnumber.simulator.scripted import (
    apply_partial_reporting,
    apply_reporting_scenario,
    apply_right_truncation,
    extend_R_to_latent_grid,
    make_observed_R_curve,
)


def test_make_piecewise_R_curve_default_values():
    R = make_observed_R_curve("piecewise", T=T)
    assert R.shape == (T,)
    assert np.all(R > 0)
    assert np.allclose(R[:30], 2.0)
    assert np.allclose(R[30:65], 0.8)
    assert np.allclose(R[65:], 1.15)


def test_make_dieout_R_curve_default_values():
    R = make_observed_R_curve("dieout", T=T)
    assert R.shape == (T,)
    assert np.allclose(R[:26], 1.5)
    assert np.allclose(R[26:], 0.6)


def test_logistic_up_down_R_curve_is_positive():
    R = make_observed_R_curve("logistic_up_down", T=T)
    assert R.shape == (T,)
    assert np.all(R > 0)
    assert R.max() > R[0]
    assert R.max() > R[-1]


def test_make_pulse_rect_is_flat_then_spike_then_flat():
    R = make_observed_R_curve("pulse", T=T, base=1.0, spike=2.5,
                              start_day=45, width=10, shape="rect")
    assert R.shape == (T,)
    assert np.all(R > 0)
    assert np.allclose(R[:45], 1.0)
    assert np.allclose(R[45:55], 2.5)
    assert np.allclose(R[55:], 1.0)


def test_make_pulse_tri_peaks_near_centre():
    R = make_observed_R_curve("pulse", T=T, base=1.0, spike=3.0,
                              start_day=40, width=11, shape="tri")
    assert R.max() <= 3.0 + 1e-9
    assert R.max() > 1.0
    assert 43 <= int(np.argmax(R)) <= 47


def test_make_pulse_rejects_unknown_shape():
    with pytest.raises(ValueError):
        make_observed_R_curve("pulse", T=T, shape="wobble")


def test_dieout_direction_agnostic_supports_step_up():
    # step UP needs no new kind: post_value > pre_value
    R = make_observed_R_curve("dieout", T=T, pre_value=0.8, post_value=1.6, change_day=50)
    assert np.allclose(R[:50], 0.8)
    assert np.allclose(R[50:], 1.6)


def test_extend_R_to_latent_grid_prepends_first_value():
    R_obs = np.linspace(1.0, 2.0, T)
    R_latent = extend_R_to_latent_grid(R_obs, K_m=K_m)
    assert R_latent.shape == (N_DYN,)
    assert np.allclose(R_latent[: K_m - 1], R_obs[0])
    assert np.allclose(R_latent[K_m - 1:], R_obs)


def test_right_truncation_zeros_final_k_days_only():
    D = torch.arange(10, dtype=torch.float32)
    out = apply_right_truncation(D, 3)
    assert torch.equal(out[:7], D[:7])
    assert torch.equal(out[7:], torch.zeros(3))
    assert torch.equal(D, torch.arange(10, dtype=torch.float32))


def test_partial_reporting_reduces_final_days_and_preserves_shape():
    D = torch.ones(2, T)
    out = apply_partial_reporting(D)
    assert out.shape == D.shape
    assert torch.all(out >= 0)
    assert torch.allclose(out[:, :-14], D[:, :-14])
    assert torch.all(out[:, -1] < out[:, -4])
    assert torch.allclose(out[:, -4], out[:, -8])
    assert torch.all(out[:, -8] < out[:, -15])


def test_reporting_complete_is_identity_copy():
    D = torch.arange(12, dtype=torch.float32)
    out = apply_reporting_scenario(D, "complete")
    assert torch.equal(out, D)
    assert out is not D
