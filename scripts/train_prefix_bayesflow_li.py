#!/usr/bin/env python3
"""Train a prefix-aware CNN–BiLSTM + MAF posterior over the full (L, I) path."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _common import dump_config, make_results_dir, resolve_device, seed_all  # noqa: E402
from sbi_bayesianreproductionnumber.evaluation.paper_metrics import trajectory_metrics  # noqa: E402
from sbi_bayesianreproductionnumber.models.estimators import JointLISequenceEstimator  # noqa: E402
from sbi_bayesianreproductionnumber.models.sbi import PrefixEpidemicEmbedding  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve  # noqa: E402
from sbi_bayesianreproductionnumber.training.prefix_conditioning import (  # noqa: E402
    build_prefix_conditioning,
)
from sbi_bayesianreproductionnumber.training.simulate_dataset import (  # noqa: E402
    simulate_L_I_D_batch,
)


def simulate(args, n: int, seed: int):
    mu = prior_mean_curve("smooth", N_DYN)
    return simulate_L_I_D_batch(
        torch.zeros(n, 2), args.lam0, observation="poisson", seed=seed, log_every=0,
        latent="ou", latent_params={"phi": args.phi, "sigma": args.sigma, "mu": mu},
    )


def evaluate(posterior, args, device: str) -> list[dict]:
    L, I, D = simulate(args, args.n_test, args.seed + 1)
    rows = []
    for length in args.eval_lengths:
        conditioning = build_prefix_conditioning(D, length).to(device)
        L_samples, I_samples = [], []
        for index in range(args.n_test):
            draws = posterior.sample(
                (args.n_post,), x=conditioning[index:index + 1], show_progress_bars=False,
            ).cpu().numpy()
            L_samples.append(draws[:, :N_DYN])
            I_samples.append(np.expm1(draws[:, N_DYN:]).clip(min=0))
        L_samples, I_samples = np.asarray(L_samples), np.asarray(I_samples)
        for target, truth, samples in (
            ("L", L.numpy(), L_samples),
            ("R", np.exp(L.numpy()), np.exp(L_samples)),
            ("log1pI", np.log1p(I.numpy()), np.log1p(I_samples)),
        ):
            rows.append({"observed_length": length, "target": target,
                         **trajectory_metrics(truth, samples)})
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims", type=int, default=100000)
    parser.add_argument("--min-prefix", type=int, default=60)
    parser.add_argument("--max-prefix", type=int, default=100)
    parser.add_argument("--eval-lengths", default="60,80,100")
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--summary-dim", type=int, default=128)
    parser.add_argument("--cnn-branch-channels", type=int, default=32)
    parser.add_argument("--lstm-hidden", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--hidden-features", type=int, default=128)
    parser.add_argument("--num-transforms", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--stop-after-epochs", type=int, default=30)
    parser.add_argument("--max-num-epochs", type=int, default=500)
    parser.add_argument("--n-test", type=int, default=50)
    parser.add_argument("--n-post", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--tag", default="prefix-bayesflow")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.eval_lengths = [int(value) for value in args.eval_lengths.split(",") if value.strip()]
    if not 1 <= args.min_prefix <= args.max_prefix <= T:
        parser.error(f"prefix bounds must satisfy 1 <= min <= max <= {T}")
    if args.smoke:
        args.n_sims = min(args.n_sims, 64)
        args.n_test = min(args.n_test, 2)
        args.n_post = min(args.n_post, 5)
        args.stop_after_epochs = 2
        args.max_num_epochs = 2
        args.batch_size = min(args.batch_size, 32)
        args.summary_dim = min(args.summary_dim, 16)
        args.cnn_branch_channels = min(args.cnn_branch_channels, 4)
        args.lstm_hidden = min(args.lstm_hidden, 16)
        args.hidden_features = min(args.hidden_features, 16)
        args.num_transforms = min(args.num_transforms, 2)
        args.eval_lengths = [args.min_prefix]
    args.mean_kind = "smooth"
    args.observation = "poisson"
    return args


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    device = resolve_device(args.device)
    out = make_results_dir(suffix=args.tag)
    mu = prior_mean_curve("smooth", N_DYN)
    simulation_start = time.perf_counter()
    L, I, D = simulate(args, args.n_sims, args.seed)
    simulation_seconds = time.perf_counter() - simulation_start
    generator = torch.Generator().manual_seed(args.seed + 17)
    lengths = torch.randint(
        args.min_prefix, args.max_prefix + 1, (args.n_sims,), generator=generator,
    )
    conditioning = build_prefix_conditioning(D, lengths)
    embedding = PrefixEpidemicEmbedding(
        summary_dim=args.summary_dim, cnn_branch_channels=args.cnn_branch_channels,
        lstm_hidden=args.lstm_hidden, lstm_layers=args.lstm_layers, bidirectional=True,
    )
    estimator = JointLISequenceEstimator(
        phi=args.phi, sigma=args.sigma, mean_kind="smooth", mu=mu,
        density_estimator="maf", summary_dim=args.summary_dim,
        hidden_features=args.hidden_features, num_transforms=args.num_transforms,
        embedding=embedding, device=device,
    )
    training_start = time.perf_counter()
    estimator.fit(
        L, I, conditioning, training_batch_size=args.batch_size,
        learning_rate=args.learning_rate, stop_after_epochs=args.stop_after_epochs,
        max_num_epochs=args.max_num_epochs, clip_max_norm=5.0,
        show_train_summary=not args.smoke,
    )
    training_seconds = time.perf_counter() - training_start
    checkpoint = out / "checkpoints/prefix_posterior.pkl"
    with checkpoint.open("wb") as handle:
        pickle.dump(estimator.posterior, handle)
    rows = evaluate(estimator.posterior, args, device)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "prefix_validation_metrics.csv", index=False)
    dump_config(out, vars(args), extras={
        "checkpoint": str(checkpoint), "simulation_seconds": simulation_seconds,
        "training_seconds": training_seconds, "conditioning_width": 3 * T + 1,
        "target": "full [L, log1p(I)]", "padding_is_observed": False,
    })
    print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
