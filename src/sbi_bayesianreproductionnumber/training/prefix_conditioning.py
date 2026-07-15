"""Fixed-width, explicitly masked conditioning for prefix-trained BayesFlow models."""

from __future__ import annotations

import torch


def build_prefix_conditioning(
    detections: torch.Tensor,
    observed_lengths: torch.Tensor | int,
) -> torch.Tensor:
    """Encode counts, observation mask, normalized time, and normalized cutoff.

    For observation width ``T`` the returned tensor has width ``3*T + 1``. Counts after
    the requested prefix are set to zero before concatenation, so arbitrary values in the
    storage padding can never leak into the summary network.
    """
    detections = torch.as_tensor(detections, dtype=torch.float32)
    if detections.ndim == 1:
        detections = detections.unsqueeze(0)
    if detections.ndim != 2:
        raise ValueError("detections must have shape (batch, T) or (T,)")
    batch, width = detections.shape
    lengths = torch.as_tensor(observed_lengths, device=detections.device, dtype=torch.long)
    if lengths.ndim == 0:
        lengths = lengths.repeat(batch)
    if lengths.shape != (batch,):
        raise ValueError(f"observed_lengths must have shape ({batch},)")
    if torch.any(lengths < 1) or torch.any(lengths > width):
        raise ValueError(f"observed lengths must lie in [1, {width}]")
    positions = torch.arange(width, device=detections.device)
    mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
    masked_counts = torch.where(mask, detections, torch.zeros_like(detections))
    time = positions.float() / max(width - 1, 1)
    time = time.unsqueeze(0).expand(batch, -1)
    cutoff = (lengths.float() - 1) / max(width - 1, 1)
    return torch.cat([masked_counts, mask.float(), time, cutoff.unsqueeze(1)], dim=1)


def unpack_prefix_conditioning(conditioning: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Inverse the stable ``3*T+1`` conditioning layout."""
    conditioning = torch.as_tensor(conditioning, dtype=torch.float32)
    if conditioning.ndim == 1:
        conditioning = conditioning.unsqueeze(0)
    width, remainder = divmod(conditioning.shape[1] - 1, 3)
    if remainder or width < 1:
        raise ValueError("prefix conditioning width must equal 3*T+1")
    counts = conditioning[:, :width]
    mask = conditioning[:, width:2 * width]
    time = conditioning[:, 2 * width:3 * width]
    cutoff = conditioning[:, -1:]
    return counts, mask, time, cutoff


__all__ = ["build_prefix_conditioning", "unpack_prefix_conditioning"]
