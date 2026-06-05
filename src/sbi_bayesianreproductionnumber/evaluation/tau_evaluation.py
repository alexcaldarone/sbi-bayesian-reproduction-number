"""Per-test-observation joint sampling, returning tau-marginal SBC bundle."""

from __future__ import annotations

import numpy as np
import torch


def evaluate(posterior, theta_test: torch.Tensor, D_test: torch.Tensor,
             n_samples: int, *, max_obs: int | None = None,
             label: str = "") -> dict:
    """For each row in (theta_test, D_test): sample joint posterior, extract tau.

    Returns a dict with arrays (mean, true, q025, q975, ranks) of length n_obs,
    where mean/true/q-quantiles are in tau^2 units and ranks are over raw tau.
    """
    n_obs = D_test.shape[0] if max_obs is None else min(max_obs, D_test.shape[0])
    out_mean, out_true, out_q025, out_q975, ranks = [], [], [], [], []
    for i in range(n_obs):
        tau_true_i = float(theta_test[i, 0])
        D_i = D_test[i]
        samples = posterior.sample((n_samples,), x=D_i, show_progress_bars=False)[:, 0]
        if samples.is_cuda:
            samples = samples.cpu()
        tau2_samples = (samples ** 2).numpy()
        out_mean.append(tau2_samples.mean())
        out_true.append(tau_true_i ** 2)
        out_q025.append(np.quantile(tau2_samples, 0.025))
        out_q975.append(np.quantile(tau2_samples, 0.975))
        ranks.append(int((samples.numpy() < tau_true_i).sum()))
        if (i + 1) % max(1, n_obs // 5) == 0:
            print(f"  [{label}] {i + 1}/{n_obs}")
    return dict(
        mean=np.array(out_mean), true=np.array(out_true),
        q025=np.array(out_q025), q975=np.array(out_q975),
        ranks=np.array(ranks), n_samples=n_samples,
    )
