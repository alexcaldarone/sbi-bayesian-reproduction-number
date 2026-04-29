from __future__ import annotations

import torch
from sbi.inference import SNPE
from sbi.utils import BoxUniform


def make_box_prior(theta: torch.Tensor) -> BoxUniform:
    low = theta.min(0).values
    high = theta.max(0).values
    pad = (high - low).clamp_min(1e-3) * 0.05
    return BoxUniform(low=low - pad, high=high + pad)


def train_npe(theta: torch.Tensor, obs: torch.Tensor, config: dict, device: torch.device | str = "cpu"):
    prior = make_box_prior(theta)
    prior = prior.to(device)
    inference = SNPE(prior=prior, density_estimator=config.get("density_estimator", "maf"), device=device)
    inference = inference.append_simulations(theta.float(), obs.float())
    density = inference.train(
        training_batch_size=int(config.get("batch_size", 128)),
        max_num_epochs=int(config.get("epochs", 50)),
        validation_fraction=float(config.get("validation_fraction", 0.1)),
        show_train_summary=False,
    )
    return inference.build_posterior(density)
