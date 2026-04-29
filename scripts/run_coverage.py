from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from svisbi.io import load_batch, load_config, load_tensor_dict, write_json
from svisbi.metrics import summarize_samples
from svisbi.models import get_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--theta-mode", default="sbi_samples")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    model = get_model(config["model"])
    batch = load_batch(run_dir / f"{args.split}.pt")
    joint = load_tensor_dict(run_dir / f"joint_{args.split}_{args.theta_mode}.pt")
    samples = joint["samples"]
    truth = model.latent_truth(batch)
    # summarize per dataset then average scalar metrics
    per_item = []
    for i in range(batch.obs.shape[0]):
        sample_i = {k: v[i] for k, v in samples.items()}
        truth_i = {k: v[i] for k, v in truth.items() if k in sample_i}
        per_item.append(summarize_samples(sample_i, truth_i))
    agg = {}
    for item in per_item:
        for key, vals in item.items():
            agg.setdefault(key, {})
            for metric, value in vals.items():
                agg[key].setdefault(metric, []).append(value)
    out = {
        key: {metric: sum(values) / max(len(values), 1) for metric, values in metrics.items()}
        for key, metrics in agg.items()
    }
    write_json(run_dir / f"coverage_{args.split}_{args.theta_mode}.json", out)
    print(out)


if __name__ == "__main__":
    main()

