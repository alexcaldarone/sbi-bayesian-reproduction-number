from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from svisbi.io import load_config, make_run_dir, save_batch, write_json
from svisbi.models import get_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(config, args.config)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = get_model(config["model"])
    data_cfg = config.get("data", {})
    seed = int(config.get("experiment", {}).get("seed", 0))
    splits = {
        "train": int(data_cfg.get("n_train", 256)),
        "val": int(data_cfg.get("n_val", 64)),
        "test": int(data_cfg.get("n_test", 64)),
    }
    for offset, (name, n) in enumerate(splits.items()):
        theta = model.sample_theta(n)
        batch = model.simulate(theta, seed=seed + offset)
        save_batch(run_dir / f"{name}.pt", batch)
    write_json(run_dir / "data_metadata.json", {"splits": splits, "model": model.name})
    print(run_dir)


if __name__ == "__main__":
    main()

