#!/usr/bin/env python3
"""Train the supported conditional flow-matching posterior."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import yaml

from sbi_bayesianreproductionnumber.datasets import load_epidemic_batch
from sbi_bayesianreproductionnumber.posterior import build_checkpoint_metadata, save_posterior
from sbi_bayesianreproductionnumber.training.api import CFMTrainingConfig, train_cfm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-id")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    resolved = yaml.safe_load(args.config.read_text()) or {}
    values = dict(resolved.get("cfm", resolved.get("cfm_training", resolved)))
    allowed = set(CFMTrainingConfig.__dataclass_fields__)
    settings = CFMTrainingConfig(**{key: value for key, value in values.items() if key in allowed})
    if args.smoke:
        settings = replace(
            settings,
            d_model=min(settings.d_model, 16),
            n_heads=min(settings.n_heads, 2),
            n_encoder_layers=1,
            n_vector_layers=1,
            dim_feedforward=32,
            dropout=0.0,
            epochs=1,
            batch_size=min(settings.batch_size, 8),
            physical_batch_size=None,
        )
    batch = load_epidemic_batch(args.dataset)
    model = train_cfm(batch, settings)
    metadata = build_checkpoint_metadata(
        method="flow_matching",
        architecture=(
            "transformer_vector_field_with_ar1_tokens"
            if batch.config.infer_phi or batch.config.infer_sigma
            else "transformer_vector_field"
        ),
        simulator=batch.config,
        seed=settings.seed,
        training={
            **settings.to_dict(),
            "n_simulations": len(batch),
            "infer_phi": batch.config.infer_phi,
            "infer_sigma": batch.config.infer_sigma,
            "target_order": ["L", "log1p_I"]
            + (["scaled_logit_phi"] if batch.config.infer_phi else [])
            + (["scaled_logit_log_sigma"] if batch.config.infer_sigma else []),
        },
        artifact_id=args.artifact_id,
    )
    save_posterior(model, args.output, metadata)
    print(args.output)


if __name__ == "__main__":
    main()
