from __future__ import annotations

from typing import Dict

import torch


def quantile_summary(samples: torch.Tensor, probs: tuple[float, ...] = (0.05, 0.5, 0.95)) -> Dict[str, torch.Tensor]:
    q = torch.quantile(samples.float(), torch.tensor(probs, device=samples.device), dim=0)
    return {f"q{int(p * 100):02d}": q[i].cpu() for i, p in enumerate(probs)}


def coverage(samples: torch.Tensor, truth: torch.Tensor, low: float = 0.05, high: float = 0.95) -> torch.Tensor:
    lo = torch.quantile(samples.float(), low, dim=0)
    hi = torch.quantile(samples.float(), high, dim=0)
    return ((truth >= lo.cpu()) & (truth <= hi.cpu())).float()


def interval_score(samples: torch.Tensor, truth: torch.Tensor, alpha: float = 0.1) -> torch.Tensor:
    lo = torch.quantile(samples.float(), alpha / 2.0, dim=0).cpu()
    hi = torch.quantile(samples.float(), 1.0 - alpha / 2.0, dim=0).cpu()
    width = hi - lo
    below = (lo - truth).clamp_min(0.0)
    above = (truth - hi).clamp_min(0.0)
    return width + (2.0 / alpha) * (below + above)


def rmse(samples: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    mean = samples.float().mean(0).cpu()
    return torch.sqrt(torch.mean((mean - truth) ** 2))


def summarize_samples(samples: Dict[str, torch.Tensor], truth: Dict[str, torch.Tensor]) -> dict:
    out: dict = {}
    for key, sample in samples.items():
        if key not in truth:
            continue
        tr = truth[key]
        if sample.ndim >= 2 and sample.shape[1:] == tr.shape:
            cov = coverage(sample, tr)
            out[key] = {
                "coverage_mean": float(cov.mean()),
                "rmse": float(rmse(sample, tr)),
                "interval_score": float(interval_score(sample, tr).mean()),
                "interval_width": float((torch.quantile(sample.float(), 0.95, dim=0) - torch.quantile(sample.float(), 0.05, dim=0)).mean()),
            }
    return out

