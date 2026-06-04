from __future__ import annotations

import argparse
from pathlib import Path

import torch

import _bootstrap  # noqa: F401

from svisbi.io import load_batch, load_config, load_tensor_dict
from svisbi.metrics import (
    plot_coverage_by_time,
    plot_latent_paths,
    plot_posterior_predictive,
    plot_theta_examples,
)
from svisbi.models import get_model


def build_predictive(model, samples: dict[str, torch.Tensor], theta_samples: torch.Tensor) -> torch.Tensor | None:
    preds = []
    try:
        for i in range(theta_samples.shape[0]):
            lat_i = {k: v[i].unsqueeze(1) for k, v in samples.items()}
            theta_i = theta_samples[i]
            pred_i = model.posterior_predictive(lat_i, theta_i, n_samples=1)
            pred_i = pred_i.squeeze(1).cpu()
            preds.append(pred_i)
    except Exception as exc:
        print(f"Skipping posterior predictive plot: {exc}", flush=True)
        return None
    if not preds:
        return None
    return torch.stack(preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--theta-mode", default="sbi_samples")
    parser.add_argument("--max-examples", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    plot_dir = run_dir / "plots" / args.theta_mode
    plot_dir.mkdir(parents=True, exist_ok=True)
    model = get_model(config["model"])
    batch = load_batch(run_dir / f"{args.split}.pt")
    joint = load_tensor_dict(run_dir / f"joint_{args.split}_{args.theta_mode}.pt")
    samples = joint["samples"]
    theta_samples = joint["theta_samples"]
    truth = model.latent_truth(batch)

    written = []
    written.extend(plot_latent_paths(samples, truth, batch.obs, plot_dir, max_examples=args.max_examples))
    detail_path = run_dir / f"coverage_detail_{args.split}_{args.theta_mode}.pt"
    if detail_path.exists():
        detail = load_tensor_dict(detail_path)
        written.extend(plot_coverage_by_time(detail, plot_dir))
    pred = build_predictive(model, samples, theta_samples)
    if pred is not None:
        path = plot_posterior_predictive(pred, batch.obs, plot_dir, max_examples=args.max_examples)
        if path is not None:
            written.append(path)
    path = plot_theta_examples(theta_samples, batch.theta, plot_dir, max_examples=args.max_examples)
    if path is not None:
        written.append(path)
    print(f"Wrote {len(written)} diagnostic plot(s) to {plot_dir}", flush=True)
    for path in written:
        print(f"  {path}", flush=True)


if __name__ == "__main__":
    main()
