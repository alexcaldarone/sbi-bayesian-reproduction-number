"""Readable construction and training routines for the paper's supported models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ..models.sbi import TransformerEpidemicEmbedding
from ..posterior import BayesFlowEstimator, ConditionalFlowMatchingPosterior
from ..types import EpidemicBatch, EpidemicTrajectory


@dataclass(frozen=True)
class BayesFlowTrainingConfig:
    """Complete model and optimizer settings for CNN–LSTM/Transformer MAF training."""

    architecture: str = "cnn_lstm"
    density_estimator: str = "maf"
    summary_dim: int = 128
    cnn_branch_channels: int = 32
    lstm_hidden: int = 128
    lstm_layers: int = 2
    bidirectional: bool = True
    transformer_d_model: int = 128
    transformer_n_heads: int = 4
    transformer_n_encoder_layers: int = 1
    transformer_n_cross_layers: int = 1
    transformer_dim_feedforward: int = 256
    transformer_dropout: float = 0.1
    transformer_use_delay_bias: bool = True
    transformer_num_summary_tokens: int = 1
    transformer_use_latent_self_attention: bool = False
    hidden_features: int = 128
    num_transforms: int = 8
    batch_size: int = 256
    learning_rate: float = 1e-4
    validation_fraction: float = 0.10
    max_num_epochs: int = 2_147_483_647
    stop_after_epochs: int = 30
    clip_max_norm: float = 5.0
    device: str = "cpu"
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CFMTrainingConfig:
    """Transformer vector-field and optimizer settings for conditional flow matching."""

    d_model: int = 128
    n_heads: int = 4
    n_encoder_layers: int = 2
    n_vector_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1
    epochs: int = 100
    batch_size: int = 128
    physical_batch_size: int | None = None
    learning_rate: float = 1e-4
    device: str = "cpu"
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def seed_training(seed: int) -> None:
    """Seed every RNG used by model initialization, batching, and flow objectives."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_bayesflow(batch: EpidemicBatch, settings: BayesFlowTrainingConfig) -> BayesFlowEstimator:
    """Construct the paper BayesFlow posterior for one fixed simulator geometry."""

    if settings.architecture not in {"cnn_lstm", "transformer"}:
        raise ValueError("architecture must be 'cnn_lstm' or 'transformer'")
    if settings.density_estimator != "maf":
        raise ValueError("the paper-supported BayesFlow density estimator is MAF")

    embedding = None
    if settings.architecture == "transformer":
        embedding = TransformerEpidemicEmbedding(
            summary_dim=settings.summary_dim,
            d_model=settings.transformer_d_model,
            n_heads=settings.transformer_n_heads,
            n_encoder_layers=settings.transformer_n_encoder_layers,
            n_cross_layers=settings.transformer_n_cross_layers,
            dim_feedforward=settings.transformer_dim_feedforward,
            dropout=settings.transformer_dropout,
            use_delay_bias=settings.transformer_use_delay_bias,
            num_summary_tokens=settings.transformer_num_summary_tokens,
            use_latent_self_attention=settings.transformer_use_latent_self_attention,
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
        cnn_branch_channels=settings.cnn_branch_channels,
        lstm_hidden=settings.lstm_hidden,
        lstm_layers=settings.lstm_layers,
        bidirectional=settings.bidirectional,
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
    """Fit the supported SNPE/MAF posterior on a fixed-length simulated batch."""

    seed_training(settings.seed)
    estimator = build_bayesflow(batch, settings)
    estimator.fit(
        torch.from_numpy(batch.L),
        torch.from_numpy(batch.I),
        torch.from_numpy(batch.D),
        phi=torch.from_numpy(batch.phi) if batch.phi is not None else None,
        sigma=torch.from_numpy(batch.sigma) if batch.sigma is not None else None,
        training_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        validation_fraction=settings.validation_fraction,
        max_num_epochs=settings.max_num_epochs,
        stop_after_epochs=settings.stop_after_epochs,
        clip_max_norm=settings.clip_max_norm,
        show_train_summary=False,
    )
    return estimator


def build_cfm(batch: EpidemicBatch, settings: CFMTrainingConfig) -> ConditionalFlowMatchingPosterior:
    """Construct the sequence-native conditional flow-matching posterior."""

    return ConditionalFlowMatchingPosterior(
        d_model=settings.d_model,
        n_heads=settings.n_heads,
        n_encoder_layers=settings.n_encoder_layers,
        n_vector_layers=settings.n_vector_layers,
        dim_feedforward=settings.dim_feedforward,
        dropout=settings.dropout,
        k_m=batch.config.k_m,
    ).to(settings.device)


class _TrajectoryDataset(Dataset):
    def __init__(self, trajectories: Sequence[EpidemicTrajectory]):
        self.trajectories = list(trajectories)

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, index: int) -> EpidemicTrajectory:
        return self.trajectories[index]


def collate_variable_trajectories(
    trajectories: Sequence[EpidemicTrajectory],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length trajectories and return explicit latent/observation masks."""

    if not trajectories:
        raise ValueError("cannot collate an empty trajectory batch")
    batch_size = len(trajectories)
    max_observed = max(item.D.size for item in trajectories)
    max_latent = max(item.L.size for item in trajectories)
    L = torch.zeros(batch_size, max_latent)
    I = torch.zeros(batch_size, max_latent)
    D = torch.zeros(batch_size, max_observed)
    latent_mask = torch.zeros(batch_size, max_latent, dtype=torch.bool)
    observed_mask = torch.zeros(batch_size, max_observed, dtype=torch.bool)
    for index, item in enumerate(trajectories):
        n_latent = item.L.size
        n_observed = item.D.size
        L[index, :n_latent] = torch.from_numpy(item.L)
        I[index, :n_latent] = torch.from_numpy(item.I)
        D[index, :n_observed] = torch.from_numpy(item.D)
        latent_mask[index, :n_latent] = True
        observed_mask[index, :n_observed] = True
    return L, I, D, latent_mask, observed_mask


def _cfm_epoch(
    model: ConditionalFlowMatchingPosterior,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    settings: CFMTrainingConfig,
) -> float:
    physical_batch = settings.physical_batch_size or settings.batch_size
    if settings.batch_size % physical_batch:
        raise ValueError("CFM batch_size must be divisible by physical_batch_size")
    accumulation_steps = settings.batch_size // physical_batch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_cases = 0
    pending = 0
    for L, I, D, latent_mask, observed_mask in loader:
        L = L.to(settings.device)
        I = I.to(settings.device)
        D = D.to(settings.device)
        latent_mask = latent_mask.to(settings.device)
        observed_mask = observed_mask.to(settings.device)
        loss = model.loss(L, I, D, latent_mask, observed_mask)
        if not torch.isfinite(loss):
            raise RuntimeError("CFM training produced a non-finite loss")
        (loss / accumulation_steps).backward()
        pending += 1
        if pending == accumulation_steps:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
        total_loss += float(loss.detach()) * L.shape[0]
        total_cases += L.shape[0]
    if pending:
        correction = accumulation_steps / pending
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(correction)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total_loss / max(total_cases, 1)


def _train_cfm_loader(
    model: ConditionalFlowMatchingPosterior,
    loader: DataLoader,
    settings: CFMTrainingConfig,
) -> ConditionalFlowMatchingPosterior:
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    history = []
    for epoch in range(settings.epochs):
        mean_loss = _cfm_epoch(model, loader, optimizer, settings)
        history.append({"epoch": epoch + 1, "training_loss": mean_loss})
        print(f"CFM epoch {epoch + 1}/{settings.epochs}: loss={mean_loss:.6f}")
    model.training_history = history
    return model.eval()


def train_cfm(batch: EpidemicBatch, settings: CFMTrainingConfig) -> ConditionalFlowMatchingPosterior:
    """Train CFM on a fixed-length batch, as used by rolling and horizon studies."""

    seed_training(settings.seed)
    model = build_cfm(batch, settings)
    L = torch.from_numpy(batch.L)
    I = torch.from_numpy(batch.I)
    D = torch.from_numpy(batch.D)
    latent_mask = torch.ones_like(L, dtype=torch.bool)
    model.fit_standardizer(L, I, latent_mask)
    physical_batch = settings.physical_batch_size or settings.batch_size
    dataset = TensorDataset(
        L,
        I,
        D,
        latent_mask,
        torch.ones_like(D, dtype=torch.bool),
    )
    loader = DataLoader(dataset, batch_size=physical_batch, shuffle=True)
    return _train_cfm_loader(model, loader, settings)


def train_variable_length_cfm(
    trajectories: Sequence[EpidemicTrajectory],
    settings: CFMTrainingConfig,
    *,
    k_m: int,
) -> ConditionalFlowMatchingPosterior:
    """Train the paper CFM on mixed observation lengths using masks in every batch."""

    if not trajectories:
        raise ValueError("variable-length CFM training requires trajectories")
    seed_training(settings.seed)
    model = ConditionalFlowMatchingPosterior(
        d_model=settings.d_model,
        n_heads=settings.n_heads,
        n_encoder_layers=settings.n_encoder_layers,
        n_vector_layers=settings.n_vector_layers,
        dim_feedforward=settings.dim_feedforward,
        dropout=settings.dropout,
        k_m=k_m,
    ).to(settings.device)
    all_L, all_I, _, all_latent_mask, _ = collate_variable_trajectories(trajectories)
    model.fit_standardizer(all_L, all_I, all_latent_mask)
    physical_batch = settings.physical_batch_size or settings.batch_size
    loader = DataLoader(
        _TrajectoryDataset(trajectories),
        batch_size=physical_batch,
        shuffle=True,
        collate_fn=collate_variable_trajectories,
    )
    return _train_cfm_loader(model, loader, settings)


__all__ = [
    "BayesFlowTrainingConfig",
    "CFMTrainingConfig",
    "build_bayesflow",
    "build_cfm",
    "collate_variable_trajectories",
    "seed_training",
    "train_bayesflow",
    "train_cfm",
    "train_variable_length_cfm",
]
