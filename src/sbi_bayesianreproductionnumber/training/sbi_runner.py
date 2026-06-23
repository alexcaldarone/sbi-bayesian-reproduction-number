"""Thin wrappers around `sbi.inference.{SNPE,SNLE,SNRE}` + posterior_nn.

Each function configures the density estimator (optionally with an embedding net),
calls `append_simulations` + `train`, and returns the built posterior.
"""

from __future__ import annotations

from typing import Any

import torch
from sbi.inference import SNLE, SNPE, SNRE
from sbi.neural_nets import posterior_nn


def train_snpe(prior, theta: torch.Tensor, x: torch.Tensor, *,
               density_estimator: str = "maf",
               embedding_net: torch.nn.Module | None = None,
               hidden_features: int = 50,
               num_transforms: int = 5,
               training_batch_size: int = 50,
               device: str = "cpu",
               show_train_summary: bool = True,
               data_device: str = "cpu",
               z_score_x: str = "independent",
               z_score_theta: str = "independent",
               **train_kwargs: Any) -> Any:
    """Train SNPE with an optional embedding net; return built posterior.

    Use z_score_x="none" when the embedding net already normalizes x (e.g. the epidemic
    embedding applies log1p(D)); z-scoring raw counts with extreme outliers is harmful.
    Extra `train_kwargs` (e.g. `max_num_epochs`, `stop_after_epochs`) are forwarded to
    `inference.train`.
    """
    if embedding_net is not None:
        de = posterior_nn(
            model=density_estimator,
            embedding_net=embedding_net,
            hidden_features=hidden_features,
            num_transforms=num_transforms,
            z_score_x=z_score_x,
            z_score_theta=z_score_theta,
        )
    else:
        de = density_estimator
    inference = SNPE(prior=prior, density_estimator=de, device=device)
    inference.append_simulations(theta, x, data_device=data_device)
    inference.train(training_batch_size=training_batch_size,
                    show_train_summary=show_train_summary, **train_kwargs)
    return inference.build_posterior()


def train_snle(prior, theta: torch.Tensor, x: torch.Tensor, *,
               density_estimator: str = "maf",
               training_batch_size: int = 50,
               device: str = "cpu",
               show_train_summary: bool = True,
               data_device: str = "cpu") -> Any:
    inference = SNLE(prior=prior, density_estimator=density_estimator, device=device)
    inference.append_simulations(theta, x, data_device=data_device)
    inference.train(training_batch_size=training_batch_size,
                    show_train_summary=show_train_summary)
    return inference.build_posterior()


def train_snre(prior, theta: torch.Tensor, x: torch.Tensor, *,
               training_batch_size: int = 50,
               device: str = "cpu",
               show_train_summary: bool = True) -> Any:
    inference = SNRE(prior=prior, device=device)
    inference.append_simulations(theta, x)
    inference.train(training_batch_size=training_batch_size,
                    show_train_summary=show_train_summary)
    return inference.build_posterior()
