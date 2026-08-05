"""Supported model construction and training routines used by the thin CLIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

from ..models.sbi import TransformerEpidemicEmbedding
from ..posterior import BayesFlowEstimator, ConditionalFlowMatchingPosterior
from ..types import EpidemicBatch


@dataclass(frozen=True)
class BayesFlowTrainingConfig:
    architecture: str = "cnn_lstm"
    density_estimator: str = "maf"
    summary_dim: int = 128
    hidden_features: int = 128
    num_transforms: int = 8
    batch_size: int = 256
    learning_rate: float = 5e-4
    max_num_epochs: int = 200
    stop_after_epochs: int = 20
    device: str = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CFMTrainingConfig:
    d_model: int = 128
    n_heads: int = 4
    n_encoder_layers: int = 2
    n_vector_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1
    epochs: int = 50
    batch_size: int = 128
    learning_rate: float = 1e-4
    device: str = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


def build_bayesflow(batch: EpidemicBatch, settings: BayesFlowTrainingConfig) -> BayesFlowEstimator:
    """Construct the paper BayesFlow posterior for one simulator geometry."""
    if settings.architecture not in {"cnn_lstm", "transformer"}:
        raise ValueError("architecture must be 'cnn_lstm' or 'transformer'")
    embedding = None
    if settings.architecture == "transformer":
        embedding = TransformerEpidemicEmbedding(
            summary_dim=settings.summary_dim,
            observation_length=batch.config.observation_length,
            k_m=batch.config.k_m,
            n_dyn=batch.config.n_dyn,
        )
    return BayesFlowEstimator(
        phi=batch.config.phi,
        sigma=batch.config.sigma,
        mean_kind=batch.config.mean_kind,
        density_estimator=settings.density_estimator,
        summary_dim=settings.summary_dim,
        hidden_features=settings.hidden_features,
        num_transforms=settings.num_transforms,
        embedding=embedding,
        device=settings.device,
        n_dyn=batch.config.n_dyn,
        infer_phi=batch.config.infer_phi,
        phi_lo=batch.config.phi_range[0],
        phi_hi=batch.config.phi_range[1],
        infer_sigma=batch.config.infer_sigma,
        sigma_lo=batch.config.sigma_range[0],
        sigma_hi=batch.config.sigma_range[1],
    )


def train_bayesflow(batch: EpidemicBatch, settings: BayesFlowTrainingConfig) -> BayesFlowEstimator:
    """Build and fit the supported SNPE/MAF posterior."""
    estimator = build_bayesflow(batch, settings)
    estimator.fit(
        torch.from_numpy(batch.L),
        torch.from_numpy(batch.I),
        torch.from_numpy(batch.D),
        phi=torch.from_numpy(batch.phi) if batch.phi is not None else None,
        sigma=torch.from_numpy(batch.sigma) if batch.sigma is not None else None,
        training_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        max_num_epochs=settings.max_num_epochs,
        stop_after_epochs=settings.stop_after_epochs,
        show_train_summary=False,
    )
    return estimator


def build_cfm(batch: EpidemicBatch, settings: CFMTrainingConfig) -> ConditionalFlowMatchingPosterior:
    """Construct the paper conditional flow-matching posterior."""
    return ConditionalFlowMatchingPosterior(
        d_model=settings.d_model,
        n_heads=settings.n_heads,
        n_encoder_layers=settings.n_encoder_layers,
        n_vector_layers=settings.n_vector_layers,
        dim_feedforward=settings.dim_feedforward,
        dropout=settings.dropout,
        k_m=batch.config.k_m,
    ).to(settings.device)


def train_cfm(batch: EpidemicBatch, settings: CFMTrainingConfig) -> ConditionalFlowMatchingPosterior:
    """Train CFM on a fixed-length batch; the model itself remains sequence-native."""
    model = build_cfm(batch, settings)
    L = torch.from_numpy(batch.L)
    I = torch.from_numpy(batch.I)
    D = torch.from_numpy(batch.D)
    theta_mask = torch.ones_like(L, dtype=torch.bool)
    model.fit_standardizer(L.to(settings.device), I.to(settings.device), theta_mask.to(settings.device))
    loader = DataLoader(TensorDataset(L, I, D), batch_size=settings.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    for _ in range(settings.epochs):
        model.train()
        for L_batch, I_batch, D_batch in loader:
            L_batch = L_batch.to(settings.device)
            I_batch = I_batch.to(settings.device)
            D_batch = D_batch.to(settings.device)
            theta = torch.ones_like(L_batch, dtype=torch.bool)
            observed = torch.ones_like(D_batch, dtype=torch.bool)
            loss = model.loss(L_batch, I_batch, D_batch, theta, observed)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()
