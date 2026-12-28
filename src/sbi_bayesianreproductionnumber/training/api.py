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
    global_loss_weight: float = 1.0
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
        infer_phi=batch.config.infer_phi,
        infer_sigma=batch.config.infer_sigma,
        phi_lo=batch.config.phi_range[0],
        phi_hi=batch.config.phi_range[1],
        sigma_lo=batch.config.sigma_range[0],
        sigma_hi=batch.config.sigma_range[1],
        global_loss_weight=settings.global_loss_weight,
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Pad trajectories and retain optional scalar AR(1) targets."""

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

    def scalar_targets(name: str) -> torch.Tensor | None:
        values = [getattr(item, name) for item in trajectories]
        present = [value is not None for value in values]
        if any(present) and not all(present):
            raise ValueError(f"{name} must be present for every trajectory or none")
        if not any(present):
            return None
        return torch.tensor(values, dtype=torch.float32)

    return (
        L,
        I,
        D,
        latent_mask,
        observed_mask,
        scalar_targets("phi"),
        scalar_targets("sigma"),
    )


def _cfm_epoch(
    model: ConditionalFlowMatchingPosterior,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    settings: CFMTrainingConfig,
) -> dict[str, float]:
    physical_batch = settings.physical_batch_size or settings.batch_size
    if settings.batch_size % physical_batch:
        raise ValueError("CFM batch_size must be divisible by physical_batch_size")
    accumulation_steps = settings.batch_size // physical_batch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals: dict[str, float] = {}
    total_cases = 0
    pending = 0
    for L, I, D, latent_mask, observed_mask, phi, sigma in loader:
        L = L.to(settings.device)
        I = I.to(settings.device)
        D = D.to(settings.device)
        latent_mask = latent_mask.to(settings.device)
        observed_mask = observed_mask.to(settings.device)
        phi = phi.to(settings.device) if phi is not None else None
        sigma = sigma.to(settings.device) if sigma is not None else None
        terms = model.loss(
            L,
            I,
            D,
            latent_mask,
            observed_mask,
            phi=phi if model.infer_phi else None,
            sigma=sigma if model.infer_sigma else None,
            return_terms=True,
        )
        loss = terms["total"]
        if not torch.isfinite(loss):
            raise RuntimeError("CFM training produced a non-finite loss")
        (loss / accumulation_steps).backward()
        pending += 1
        if pending == accumulation_steps:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
        for name, value in terms.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach()) * L.shape[0]
        total_cases += L.shape[0]
    if pending:
        correction = accumulation_steps / pending
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(correction)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {name: value / max(total_cases, 1) for name, value in totals.items()}


def _train_cfm_loader(
    model: ConditionalFlowMatchingPosterior,
    loader: DataLoader,
    settings: CFMTrainingConfig,
    validation: EpidemicBatch | None = None,
) -> ConditionalFlowMatchingPosterior:
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    history = []
    for epoch in range(settings.epochs):
        mean = _cfm_epoch(model, loader, optimizer, settings)
        row = {
            "epoch": epoch + 1,
            "training_loss": mean["total"],
            "trajectory_loss": mean["trajectory"],
        }
        if "global" in mean:
            row["global_loss"] = mean["global"]
        if validation is not None:
            model.eval()
            total = 0.0
            with torch.no_grad():
                for offset in range(0,len(validation),loader.batch_size):
                    end = offset + loader.batch_size
                    L,I,D = [torch.as_tensor(arr[offset:end],device=settings.device)
                             for arr in (validation.L,validation.I,validation.D)]
                    loss = model.loss(L,I,D,torch.ones_like(L,dtype=torch.bool),
                                      torch.ones_like(D,dtype=torch.bool))
                    total += float(loss)*len(L)
            row["validation_loss"]=total/len(validation)
        history.append(row)
        message = (
            f"CFM epoch {epoch + 1}/{settings.epochs}: "
            f"loss={mean['total']:.6f}, trajectory={mean['trajectory']:.6f}"
        )
        if "global" in mean:
            message += f", global={mean['global']:.6f}"
        print(message)
    model.training_history = history
    return model.eval()


def train_cfm(batch: EpidemicBatch, settings: CFMTrainingConfig, *, validation: EpidemicBatch | None = None) -> ConditionalFlowMatchingPosterior:
    """Train CFM on a fixed-length batch, as used by rolling and horizon studies."""

    seed_training(settings.seed)
    model = build_cfm(batch, settings)
    L = torch.from_numpy(batch.L)
    I = torch.from_numpy(batch.I)
    D = torch.from_numpy(batch.D)
    latent_mask = torch.ones_like(L, dtype=torch.bool)
    phi = torch.from_numpy(batch.phi) if batch.phi is not None else torch.zeros(len(batch))
    sigma = (
        torch.from_numpy(batch.sigma) if batch.sigma is not None else torch.zeros(len(batch))
    )
    model.fit_standardizer(
        L,
        I,
        latent_mask,
        phi=phi if model.infer_phi else None,
        sigma=sigma if model.infer_sigma else None,
    )
    physical_batch = settings.physical_batch_size or settings.batch_size
    dataset = TensorDataset(
        L,
        I,
        D,
        latent_mask,
        torch.ones_like(D, dtype=torch.bool),
        phi,
        sigma,
    )
    loader = DataLoader(dataset, batch_size=physical_batch, shuffle=True)
    return _train_cfm_loader(model, loader, settings, validation)


def train_variable_length_cfm(
    trajectories: Sequence[EpidemicTrajectory],
    settings: CFMTrainingConfig,
    *,
    k_m: int,
    infer_phi: bool = False,
    infer_sigma: bool = False,
    phi_range: tuple[float, float] = (0.80, 0.99),
    sigma_range: tuple[float, float] = (0.03, 0.25),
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
        infer_phi=infer_phi,
        infer_sigma=infer_sigma,
        phi_lo=phi_range[0],
        phi_hi=phi_range[1],
        sigma_lo=sigma_range[0],
        sigma_hi=sigma_range[1],
        global_loss_weight=settings.global_loss_weight,
    ).to(settings.device)
    all_L, all_I, _, all_latent_mask, _, phi, sigma = collate_variable_trajectories(
        trajectories
    )
    model.fit_standardizer(
        all_L,
        all_I,
        all_latent_mask,
        phi=phi if infer_phi else None,
        sigma=sigma if infer_sigma else None,
    )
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
