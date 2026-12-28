import numpy as np
import pytest
import torch

from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T
from sbi_bayesianreproductionnumber.simulator.scripted import (
    apply_partial_reporting,
    apply_reporting_scenario,
    apply_right_truncation,
    extend_R_to_latent_grid,
    make_intervention_mean_curve,
    make_observed_R_curve,
)
from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_L_I_D_batch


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


def test_intervention_mean_curve_sustained_steps_down_and_stays():
    c = 40
    mu = make_intervention_mean_curve(N_DYN, c, mu_pre=0.3, delta=0.8, ramp=1, mode="sustained")
    assert mu.shape == (N_DYN,)
    assert np.allclose(mu[:c], 0.3)                 # pre-intervention level
    assert np.allclose(mu[c:], 0.3 - 0.8)           # instantaneous drop, sustained
    assert mu[-1] == pytest.approx(0.3 - 0.8)


def test_intervention_mean_curve_ramp_is_linear():
    c, ramp = 30, 5
    mu = make_intervention_mean_curve(N_DYN, c, mu_pre=0.0, delta=1.0, ramp=ramp, mode="sustained")
    # first affected day is c (matches dieout); drop completes at c+ramp-1
    assert mu[c - 1] == pytest.approx(0.0)
    assert mu[c + ramp - 1] == pytest.approx(-1.0)
    assert np.allclose(np.diff(mu[c - 1:c + ramp]), -1.0 / ramp)


def test_intervention_mean_curve_transient_returns_to_pre_level():
    c = 30
    mu = make_intervention_mean_curve(
        N_DYN, c, mu_pre=0.2, delta=0.9, ramp=4, mode="transient", hold=10, decay=10)
    trough = c + 4 + 5                              # inside the hold window
    assert mu[trough] == pytest.approx(0.2 - 0.9)   # fully dropped during hold
    assert mu[-1] == pytest.approx(0.2)             # recovered to the original level
    assert mu.min() == pytest.approx(0.2 - 0.9)


def test_intervention_mean_curve_validates_args():
    with pytest.raises(ValueError):
        make_intervention_mean_curve(N_DYN, 40, mu_pre=0.0, delta=-0.1)
    with pytest.raises(ValueError):
        make_intervention_mean_curve(N_DYN, 40, mu_pre=0.0, delta=0.5, ramp=0)
    with pytest.raises(ValueError):
        make_intervention_mean_curve(N_DYN, 40, mu_pre=0.0, delta=0.5, mode="bogus")


def test_ou_intervention_batch_drops_in_mean_and_transient_recovers():
    # sustained: empirical mean-L is near mu_pre before the break, near mu_post well after.
    c_obs, c_lat = 50, 50 + K_m - 1
    mu_pre, delta = np.log(1.3), np.log(1.3) - np.log(0.7)
    mu_sus = make_intervention_mean_curve(N_DYN, c_lat, mu_pre=mu_pre, delta=delta,
                                          ramp=6, mode="sustained")
    L, I, D = simulate_L_I_D_batch(
        torch.zeros(400, 2), 120.0, seed=0,
        latent="ou", latent_params={"phi": 0.95, "sigma": 0.08, "mu": mu_sus})
    assert L.shape == (400, N_DYN) and D.shape[1] == T
    meanL = L.numpy().mean(axis=0)
    assert abs(meanL[c_lat - 10] - mu_pre) < 0.1                 # normal before
    assert abs(meanL[c_lat + 25] - (mu_pre - delta)) < 0.1       # dropped and stays

    # transient: mean recovers toward mu_pre by the end of the window.
    mu_tr = make_intervention_mean_curve(N_DYN, c_lat, mu_pre=mu_pre, delta=delta,
                                         ramp=6, mode="transient", hold=14, decay=14)
    L2, _, _ = simulate_L_I_D_batch(
        torch.zeros(400, 2), 120.0, seed=1,
        latent="ou", latent_params={"phi": 0.95, "sigma": 0.08, "mu": mu_tr})
    meanL2 = L2.numpy().mean(axis=0)
    assert meanL2[c_lat + 10] < mu_pre - 0.3                     # clearly dropped mid-intervention
    assert abs(meanL2[-1] - mu_pre) < 0.12                       # recovered near the original level
