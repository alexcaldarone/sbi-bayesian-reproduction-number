"""Custom training loops for the point estimator and the autoregressive flows."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..models.neural_point_estimation.tau_regressor import TauRegressor


def train_point_estimator(D_data: torch.Tensor, tau_data: torch.Tensor, *,
                          n_epochs: int = 30, lr: float = 1e-3,
                          batch: int = 256, val_frac: float = 0.1,
                          device: str = "cpu",
                          log_every: int = 5) -> TauRegressor:
    """tau_data: (N, 1) or (N,). D_data: (N, T)."""
    if tau_data.dim() == 2:
        tau_data = tau_data.squeeze(-1)
    n = D_data.shape[0]
    n_val = int(val_frac * n)
    perm = torch.randperm(n)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    D_tr, D_va = D_data[train_idx], D_data[val_idx]
    t_tr, t_va = tau_data[train_idx], tau_data[val_idx]
    loader = DataLoader(TensorDataset(D_tr, t_tr), batch_size=batch, shuffle=True)
    model = TauRegressor(T=D_data.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    D_va_d = D_va.to(device)
    t_va_d = t_va.to(device)
    for ep in range(n_epochs):
        model.train()
        for Db, tb in loader:
            Db = Db.to(device)
            tb = tb.to(device)
            loss = nn.functional.mse_loss(model(Db), tb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if log_every and (ep + 1) % log_every == 0:
            model.eval()
            with torch.no_grad():
                vl = nn.functional.mse_loss(model(D_va_d), t_va_d).item()
            print(f"  epoch {ep + 1}: val MSE(tau)={vl:.5f}")
    return model


def train_autoregressive_flow(model: nn.Module, L_data: torch.Tensor,
                              D_data: torch.Tensor, *,
                              n_epochs: int = 30, lr: float = 1e-3,
                              batch: int = 128, val_frac: float = 0.1,
                              device: str = "cpu") -> nn.Module:
    """Generic NLL loop for `AutoRegressiveLFlow` (Phase 2 Variant B)."""
    n = L_data.shape[0]
    n_val = int(val_frac * n)
    perm = torch.randperm(n)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    L_tr, D_tr = L_data[train_idx], D_data[train_idx]
    L_va, D_va = L_data[val_idx], D_data[val_idx]
    loader = DataLoader(TensorDataset(L_tr, D_tr), batch_size=batch, shuffle=True)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(n_epochs):
        model.train()
        ep_loss = 0.0
        n_seen = 0
        for L_b, D_b in loader:
            L_b = L_b.to(device)
            D_b = D_b.to(device)
            loss = -model.log_prob(L_b, D_b).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * L_b.size(0)
            n_seen += L_b.size(0)
        model.eval()
        with torch.no_grad():
            va = -model.log_prob(L_va.to(device), D_va.to(device)).mean().item()
        print(f"  epoch {ep + 1}/{n_epochs}  train NLL={ep_loss / n_seen:.3f}  val NLL={va:.3f}")
    return model


def train_li_flow(model: nn.Module, L_data: torch.Tensor, I_data: torch.Tensor,
                  D_data: torch.Tensor, *,
                  n_epochs: int = 20, lr: float = 1e-3,
                  batch: int = 12, val_frac: float = 0.1,
                  device: str = "cpu") -> nn.Module:
    """NLL loop for `AutoRegressiveLIFlow` (joint L, I; W1).

    L_data, I_data: (N, N_DYN); D_data: (N, T). log_prob takes (L, I, D).
    """
    n = L_data.shape[0]
    n_val = int(val_frac * n)
    perm = torch.randperm(n)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    L_tr, I_tr, D_tr = L_data[train_idx], I_data[train_idx], D_data[train_idx]
    L_va, I_va, D_va = L_data[val_idx], I_data[val_idx], D_data[val_idx]
    loader = DataLoader(TensorDataset(L_tr, I_tr, D_tr), batch_size=batch, shuffle=True)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(n_epochs):
        model.train()
        ep_loss = 0.0
        n_seen = 0
        for L_b, I_b, D_b in loader:
            L_b = L_b.to(device)
            I_b = I_b.to(device)
            D_b = D_b.to(device)
            loss = -model.log_prob(L_b, I_b, D_b).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * L_b.size(0)
            n_seen += L_b.size(0)
        model.eval()
        with torch.no_grad():
            va = -model.log_prob(L_va.to(device), I_va.to(device),
                                 D_va.to(device)).mean().item()
        print(f"  epoch {ep + 1}/{n_epochs}  train NLL={ep_loss / n_seen:.3f}  val NLL={va:.3f}")
    return model


def train_artau_flow(model: nn.Module, joint_data: torch.Tensor,
                     D_data: torch.Tensor, *,
                     n_epochs: int = 30, lr: float = 1e-3,
                     batch: int = 128, val_frac: float = 0.1,
                     device: str = "cpu") -> nn.Module:
    """NLL loop for `AutoRegressiveLTauFlow` (Phase 3 Variant B).

    joint_data: (N, N_DYN + 1) with rows [L_1..L_{N_DYN}, tau].
    """
    n = joint_data.shape[0]
    n_val = int(val_frac * n)
    perm = torch.randperm(n)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    j_tr, D_tr = joint_data[train_idx], D_data[train_idx]
    j_va, D_va = joint_data[val_idx], D_data[val_idx]
    loader = DataLoader(TensorDataset(j_tr, D_tr), batch_size=batch, shuffle=True)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(n_epochs):
        model.train()
        ep_loss = 0.0
        n_seen = 0
        for j_b, D_b in loader:
            j_b = j_b.to(device)
            D_b = D_b.to(device)
            loss = -model.log_prob(j_b, D_b).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * j_b.size(0)
            n_seen += j_b.size(0)
        model.eval()
        with torch.no_grad():
            va = -model.log_prob(j_va.to(device), D_va.to(device)).mean().item()
        print(f"  epoch {ep + 1}/{n_epochs}  train NLL={ep_loss / n_seen:.3f}  val NLL={va:.3f}")
    return model
