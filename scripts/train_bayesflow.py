#!/usr/bin/env python3
"""Train the supported CNN–LSTM or Transformer BayesFlow/MAF posterior."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import yaml

from sbi_bayesianreproductionnumber.datasets import load_epidemic_batch
from sbi_bayesianreproductionnumber.posterior import build_checkpoint_metadata, save_posterior
from sbi_bayesianreproductionnumber.training.api import BayesFlowTrainingConfig, train_bayesflow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-id")
    parser.add_argument("--architecture", choices=("cnn_lstm", "transformer"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    resolved = yaml.safe_load(args.config.read_text()) or {}
    section = resolved.get("bayesflow_training", resolved.get("training", resolved))
    architecture = args.architecture or "cnn_lstm"
    if isinstance(section, dict) and isinstance(section.get(architecture), dict):
        values = dict(section[architecture])
        values.setdefault("architecture", architecture)
    else:
        values = dict(section)
    allowed = set(BayesFlowTrainingConfig.__dataclass_fields__)
    settings = BayesFlowTrainingConfig(**{key: value for key, value in values.items() if key in allowed})
    if args.architecture:
        settings = replace(settings, architecture=args.architecture)
    if args.smoke:
        settings = BayesFlowTrainingConfig(
            architecture=settings.architecture,
            density_estimator=settings.density_estimator,
            summary_dim=min(settings.summary_dim, 16),
            hidden_features=min(settings.hidden_features, 16),
            num_transforms=min(settings.num_transforms, 2),
            batch_size=min(settings.batch_size, 8),
            learning_rate=settings.learning_rate,
            max_num_epochs=1,
            stop_after_epochs=1,
            device=settings.device,
        )
    batch = load_epidemic_batch(args.dataset)
    estimator = train_bayesflow(batch, settings)
    metadata = build_checkpoint_metadata(
        method="bayesflow", architecture=settings.architecture,
        simulator=batch.config, seed=batch.seed,
        training={
            **settings.to_dict(),
            "infer_phi": batch.config.infer_phi,
            "infer_sigma": batch.config.infer_sigma,
        },
        artifact_id=args.artifact_id,
    )
    save_posterior(estimator, args.output, metadata)
    print(args.output)


if __name__ == "__main__":
    main()
