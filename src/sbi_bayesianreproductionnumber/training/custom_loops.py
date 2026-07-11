"""Generic NLL training loop for the autoregressive flows."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def train_flow(model: nn.Module, targets: tuple[torch.Tensor, ...],
               D_data: torch.Tensor, *,
               n_epochs: int = 30, lr: float = 1e-3,
               batch: int = 128, val_frac: float = 0.1,
               device: str = "cpu", log_every: int = 1,
               validation_data: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None = None,
               ) -> nn.Module:
    """Maximum-likelihood loop shared by all factorized flows.

    `targets` is a tuple of target tensors (each (N, ...)) and `D_data` is (N, T); the
    model's `log_prob(*targets_batch, D_batch)` must return a per-row (batch,) tensor.
    This covers `LTauFlow` (targets=(joint,) with joint=[L, τ²]) and `LIFlow`
    (targets=(L, I)) with the same code path — they differ only in `log_prob`'s arity.
    """
    if validation_data is None:
        n = D_data.shape[0]
        n_val = int(val_frac * n)
        perm = torch.randperm(n)
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        tr = [t[train_idx] for t in targets] + [D_data[train_idx]]
        va = [t[val_idx] for t in targets] + [D_data[val_idx]]
    else:
        validation_targets, validation_D = validation_data
        if len(validation_targets) != len(targets):
            raise ValueError("validation targets must match training target arity")
        tr = [*targets, D_data]
        va = [*validation_targets, validation_D]

    loader = DataLoader(TensorDataset(*tr), batch_size=batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(*va), batch_size=batch, shuffle=False)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(n_epochs):
        model.train()
        ep_loss, n_seen = 0.0, 0
        for batch_tensors in loader:
            batch_tensors = [b.to(device) for b in batch_tensors]
            loss = -model.log_prob(*batch_tensors).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = batch_tensors[0].size(0)
            ep_loss += loss.item() * bs
            n_seen += bs
        if log_every and (ep + 1) % log_every == 0:
            model.eval()
            with torch.no_grad():
                val_loss, val_seen = 0.0, 0
                for val_tensors in val_loader:
                    val_tensors = [v.to(device) for v in val_tensors]
                    bs = val_tensors[0].size(0)
                    val_loss += -model.log_prob(*val_tensors).mean().item() * bs
                    val_seen += bs
                val_nll = val_loss / val_seen if val_seen else float("nan")
            print(f"  epoch {ep + 1}/{n_epochs}  "
                  f"train NLL={ep_loss / n_seen:.3f}  val NLL={val_nll:.3f}")
    return model
