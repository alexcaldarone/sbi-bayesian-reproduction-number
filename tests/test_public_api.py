from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import torch

from sbi_bayesianreproductionnumber import (
    EpidemicConfig,
    PosteriorSamples,
    __version__,
    simulate_epidemics,
    simulate_variable_length_epidemics,
)
from sbi_bayesianreproductionnumber.posterior import (
    BayesFlowEstimator,
    ConditionalFlowMatchingPosterior,
    build_checkpoint_metadata,
    load_posterior,
    save_posterior,
)


class FakeLegacyBayesFlowPosterior:
    def sample(self, shape, x=None, **kwargs):
        generator = torch.Generator().manual_seed(4)
        return torch.randn(shape[0], 254, generator=generator)


def test_public_version_matches_distribution():
    assert __version__ == "0.2.0"


def test_public_simulator_contract_and_reproducibility():
    config = EpidemicConfig(observation_length=12, k_m=3, k_w=4, mean_kind="flat")
    first = simulate_epidemics(config, n=2, seed=7)
    second = simulate_epidemics(config, n=2, seed=7)
    assert first.L.shape == first.I.shape == (2, 14)
    assert first.D.shape == (2, 12)
    np.testing.assert_array_equal(first.L, second.L)
    np.testing.assert_array_equal(first.D, second.D)


def test_variable_length_simulator_has_aligned_geometry():
    config = EpidemicConfig(observation_length=12, k_m=3, k_w=4, mean_kind="flat")
    trajectories = simulate_variable_length_epidemics(
        config, n=6, minimum_length=7, maximum_length=10, seed=9
    )
    assert len(trajectories) == 6
    for item in trajectories:
        assert 7 <= item.D.size <= 10
        assert item.L.size == item.I.size == item.D.size + config.k_m - 1


def test_variable_length_simulator_carries_inferred_ar1_targets():
    config = EpidemicConfig(
        observation_length=12,
        k_m=3,
        k_w=4,
        mean_kind="flat",
        infer_phi=True,
        phi_range=(0.90, 0.96),
        infer_sigma=True,
        sigma_range=(0.05, 0.10),
    )
    trajectories = simulate_variable_length_epidemics(
        config, n=4, minimum_length=8, maximum_length=10, seed=11
    )
    assert all(0.90 <= item.phi <= 0.96 for item in trajectories)
    assert all(0.05 <= item.sigma <= 0.10 for item in trajectories)


def test_posterior_samples_promotes_single_case_and_checks_scalars():
    samples = PosteriorSamples(
        L=np.zeros((4, 6)), I=np.ones((4, 6)), phi=np.arange(4), sigma=np.ones(4)
    )
    assert samples.L.shape == samples.I.shape == (1, 4, 6)
    assert samples.phi.shape == samples.sigma.shape == (1, 4)
    with pytest.raises(ValueError):
        PosteriorSamples(L=np.zeros((2, 3, 4)), I=np.zeros((2, 3, 5)))


def test_public_bayesflow_defaults_to_maf():
    estimator = BayesFlowEstimator(n_dyn=5, summary_dim=4, lstm_hidden=4, hidden_features=4)
    assert estimator.density_estimator == "maf"


def test_metadata_backed_cfm_checkpoint_roundtrip_and_mismatch(tmp_path):
    config = EpidemicConfig(observation_length=12, mean_kind="flat")
    model = ConditionalFlowMatchingPosterior(
        d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
        dim_feedforward=16, dropout=0.0,
    )
    metadata = build_checkpoint_metadata(
        method="flow_matching", architecture="transformer_vector_field",
        simulator=config, seed=3, training={"epochs": 1}, artifact_id="test-cfm",
    )
    checkpoint = save_posterior(model, tmp_path / "cfm.pt", metadata)
    loaded = load_posterior(checkpoint, expected_config=config)
    assert loaded.metadata["artifact_id"] == "test-cfm"
    with pytest.raises(ValueError, match="observation_length"):
        load_posterior(checkpoint, expected_config=EpidemicConfig(observation_length=13))


def test_loaded_cfm_returns_joint_ar1_samples(tmp_path):
    config = EpidemicConfig(
        observation_length=8,
        k_m=3,
        mean_kind="flat",
        infer_phi=True,
        infer_sigma=True,
    )
    model = ConditionalFlowMatchingPosterior(
        d_model=8,
        n_heads=2,
        n_encoder_layers=1,
        n_vector_layers=1,
        dim_feedforward=16,
        dropout=0.0,
        k_m=config.k_m,
        infer_phi=True,
        infer_sigma=True,
    )
    latent_mask = torch.ones(2, config.n_dyn, dtype=torch.bool)
    model.fit_standardizer(
        torch.randn(2, config.n_dyn),
        torch.rand(2, config.n_dyn),
        latent_mask,
        phi=torch.tensor([0.85, 0.95]),
        sigma=torch.tensor([0.05, 0.15]),
    )
    metadata = build_checkpoint_metadata(
        method="flow_matching",
        architecture="transformer_vector_field_with_ar1_tokens",
        simulator=config,
        seed=3,
        training={"epochs": 1, "infer_phi": True, "infer_sigma": True},
    )
    checkpoint = save_posterior(model, tmp_path / "cfm_ar1.pt", metadata)
    loaded = load_posterior(checkpoint, expected_config=config)
    samples = loaded.sample(np.ones(config.observation_length), 3, n_steps=2)
    assert samples.L.shape == samples.I.shape == (1, 3, config.n_dyn)
    assert samples.phi.shape == samples.sigma.shape == (1, 3)


def test_variable_length_cfm_metadata_accepts_only_trained_range(tmp_path):
    config = EpidemicConfig(observation_length=12, mean_kind="flat")
    model = ConditionalFlowMatchingPosterior(
        d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
        dim_feedforward=16, dropout=0.0,
    )
    metadata = build_checkpoint_metadata(
        method="flow_matching",
        architecture="transformer_vector_field",
        simulator=config,
        seed=3,
        training={"minimum_observation_length": 8, "maximum_observation_length": 12},
    )
    checkpoint = save_posterior(model, tmp_path / "variable.pt", metadata)
    loaded = load_posterior(
        checkpoint,
        expected_config=EpidemicConfig(observation_length=10, mean_kind="flat"),
    )
    assert loaded.minimum_observation_length == 8
    assert loaded.maximum_observation_length == 12
    with pytest.raises(ValueError, match="range"):
        load_posterior(
            checkpoint,
            expected_config=EpidemicConfig(observation_length=13, mean_kind="flat"),
        )


def test_legacy_pickle_uses_paper_geometry(tmp_path):
    checkpoint = tmp_path / "paper.pkl"
    with checkpoint.open("wb") as handle:
        pickle.dump(FakeLegacyBayesFlowPosterior(), handle)
    loaded = load_posterior(checkpoint)
    assert loaded.legacy
    draws = loaded.sample(np.ones(100), 3)
    assert draws.L.shape == draws.I.shape == (1, 3, 127)
    assert json.dumps(loaded.metadata)
