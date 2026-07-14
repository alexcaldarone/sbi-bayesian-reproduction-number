"""JointLISequenceEstimator — joint (L, I) | D via a single sbi normalizing flow.

A real NSF/MAF flow (sbi SNPE) over the flat target [L_0..L_{N_DYN-1}, y_0..y_{N_DYN-1}] with
y = log1p(I), conditioned on an ``EpidemicEmbedding`` summary of D, under the stationary OU prior.

This is the normalizing-flow counterpart to the autoregressive-Gaussian ``LIFlow`` /
``TransformerLIFlow``: it models the *same* (L, I) target, but instead of factorising
p(L, I | D) into per-step diagonal Gaussians it learns one expressive flow over the whole
254-dim target. See ``training.priors.build_L_y_prior_ou`` for why the y block of the prior is
a full-support placeholder (I is a function of L, not an independent latent).
"""

from __future__ import annotations

import torch

from ...simulator.constants import N_DYN
from ...training.priors import (
    PHI_PRIOR_HI,
    PHI_PRIOR_LO,
    SIGMA_PRIOR_HI,
    SIGMA_PRIOR_LO,
    build_L_y_ar1_prior_ou,
    build_L_y_prior_ou,
)
from ...training.sbi_runner import train_snpe
from ...training.simulate_dataset import stack_joint_L_y, stack_joint_L_y_ar1
from ..sbi.epidemic_embedding import EpidemicEmbedding


class JointLISequenceEstimator:
    """Joint [L, log1p(I)] | D flow with the stationary OU L-prior.

    Exposes the same ``fit`` / ``sample_posterior`` / ``log_prob`` surface as
    ``JointSequenceEstimator`` but typed for the (L, I) target, so the OU evaluation pipeline can
    treat it interchangeably. Not a subclass of ``BaseSequenceEstimator`` (whose signatures are
    τ²-specific).
    """

    def __init__(self, *, phi: float = 0.9, sigma: float = 0.05,
                 mean_kind: str = "flat", mu=None, y_sd: float = 10.0,
                 density_estimator: str = "nsf", summary_dim: int = 128,
                 cnn_branch_channels: int = 32, lstm_hidden: int = 128,
                 lstm_layers: int = 2, bidirectional: bool = True,
                 hidden_features: int = 128, num_transforms: int = 8,
                 embedding: torch.nn.Module | None = None,
                 device: str = "cpu", n_dyn: int = N_DYN,
                 infer_phi: bool = False, phi_lo: float = PHI_PRIOR_LO,
                 phi_hi: float = PHI_PRIOR_HI,
                 infer_sigma: bool = False, sigma_lo: float = SIGMA_PRIOR_LO,
                 sigma_hi: float = SIGMA_PRIOR_HI):
        self.device = device
        self.n_dyn = n_dyn
        self.infer_phi = infer_phi
        self.infer_sigma = infer_sigma
        if infer_phi or infer_sigma:
            self.prior = build_L_y_ar1_prior_ou(
                phi=phi, sigma=sigma, infer_phi=infer_phi, infer_sigma=infer_sigma,
                phi_lo=phi_lo, phi_hi=phi_hi, sigma_lo=sigma_lo, sigma_hi=sigma_hi,
                mean_kind=mean_kind, mu=mu, y_sd=y_sd, n_dyn=n_dyn, device=device,
            )
        else:
            self.prior = build_L_y_prior_ou(
                phi=phi, sigma=sigma, mean_kind=mean_kind, mu=mu,
                y_sd=y_sd, n_dyn=n_dyn, device=device,
            )
        # `embedding` lets callers supply an alternative summary net (e.g. a transformer);
        # default is the CNN+BiLSTM `EpidemicEmbedding`. Either way it must map D (B, T) -> (B, summary_dim)
        # and apply its own log1p(D) (the estimator trains with z_score_x="none").
        self.embedding = embedding if embedding is not None else EpidemicEmbedding(
            summary_dim=summary_dim,
            cnn_branch_channels=cnn_branch_channels,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            bidirectional=bidirectional,
        )
        self.density_estimator = density_estimator
        self.hidden_features = hidden_features
        self.num_transforms = num_transforms
        self.posterior = None

    @property
    def target_dim(self) -> int:
        """Width of ``[L, y, phi?, log sigma?]``."""
        return 2 * self.n_dyn + int(self.infer_phi) + int(self.infer_sigma)

    @property
    def phi_index(self) -> int | None:
        return 2 * self.n_dyn if self.infer_phi else None

    @property
    def sigma_index(self) -> int | None:
        if not self.infer_sigma:
            return None
        return 2 * self.n_dyn + int(self.infer_phi)

    def _pack_theta(self, L: torch.Tensor, I: torch.Tensor,
                    phi: torch.Tensor | None,
                    sigma: torch.Tensor | None) -> torch.Tensor:
        if self.infer_phi and phi is None:
            raise ValueError("infer_phi=True requires `phi`")
        if self.infer_sigma and sigma is None:
            raise ValueError("infer_sigma=True requires `sigma`")
        if self.infer_phi or self.infer_sigma:
            return stack_joint_L_y_ar1(
                L, I,
                phi=phi if self.infer_phi else None,
                sigma=sigma if self.infer_sigma else None,
                n_dyn=self.n_dyn,
            )
        return stack_joint_L_y(L, I, n_dyn=self.n_dyn)

    def fit(self, L: torch.Tensor, I: torch.Tensor, D: torch.Tensor, *,
            phi: torch.Tensor | None = None,
            sigma: torch.Tensor | None = None,
            training_batch_size: int = 256, show_train_summary: bool = True,
            **kwargs) -> "JointLISequenceEstimator":
        """Train on simulated (L, I, D)[, sigma]; returns self."""
        theta = self._pack_theta(L, I, phi, sigma)
        self.posterior = train_snpe(
            self.prior, theta, D,
            density_estimator=self.density_estimator,
            embedding_net=self.embedding,
            hidden_features=self.hidden_features,
            num_transforms=self.num_transforms,
            training_batch_size=training_batch_size,
            device=self.device,
            show_train_summary=show_train_summary,
            z_score_x="none",  # the embedding already applies log1p(D)
            **kwargs,
        )
        return self

    def _require_fitted(self):
        if self.posterior is None:
            raise RuntimeError("call fit() before sampling / log_prob")

    def sample_posterior(self, n: int, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw n posterior samples for observation D. Returns (L (n, N_DYN), I (n, N_DYN)).

        The trailing log-sigma coordinate (if ``infer_sigma``) is dropped here; use
        :meth:`sample_posterior_sigma` to obtain the sigma posterior.
        """
        self._require_fitted()
        samples = self.posterior.sample((n,), x=D, show_progress_bars=False)
        L = samples[:, :self.n_dyn]
        I = torch.expm1(samples[:, self.n_dyn:2 * self.n_dyn]).clamp(min=0.0)
        return L, I

    def sample_posterior_sigma(self, n: int, D: torch.Tensor) -> torch.Tensor:
        """Draw n posterior sigma samples (n,) for observation D. Requires ``infer_sigma``."""
        if not self.infer_sigma:
            raise RuntimeError("estimator was built with infer_sigma=False")
        self._require_fitted()
        samples = self.posterior.sample((n,), x=D, show_progress_bars=False)
        return torch.exp(samples[:, self.sigma_index])

    def sample_posterior_phi(self, n: int, D: torch.Tensor) -> torch.Tensor:
        """Draw posterior phi samples. Requires ``infer_phi``."""
        if not self.infer_phi:
            raise RuntimeError("estimator was built with infer_phi=False")
        self._require_fitted()
        samples = self.posterior.sample((n,), x=D, show_progress_bars=False)
        return samples[:, self.phi_index]

    def log_prob(self, L: torch.Tensor, I: torch.Tensor, D: torch.Tensor,
                 sigma: torch.Tensor | None = None,
                 phi: torch.Tensor | None = None) -> torch.Tensor:
        """Log density of (L, I)[, sigma] under the fitted model given D. Returns (batch,)."""
        self._require_fitted()
        theta = self._pack_theta(L, I, phi, sigma)
        return self.posterior.log_prob(theta, x=D)
