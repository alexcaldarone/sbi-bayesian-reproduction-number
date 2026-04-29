from __future__ import annotations

import argparse
from pathlib import Path

import torch

import _bootstrap  # noqa: F401

from svisbi.io import load_batch, load_config, resolve_device, save_tensor_dict, write_json
from svisbi.sbi import train_npe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(config)
    print(f"Using device: {device}")
    run_dir = Path(args.run_dir)
    train = load_batch(run_dir / "train.pt")
    posterior = train_npe(train.theta.float().to(device), train.obs.float().to(device), config.get("sbi", {}), device=device)
    torch.save(posterior, run_dir / "sbi_posterior.pt")

    val = load_batch(run_dir / "val.pt")
    n_eval = min(int(config.get("sbi", {}).get("n_eval", 256)), 2048)
    samples = []
    for i in range(val.obs.shape[0]):
        samples.append(posterior.sample((n_eval,), x=val.obs[i].float().to(device), show_progress_bars=False).cpu())
    save_tensor_dict(run_dir / "sbi_val_samples.pt", {"theta_samples": torch.stack(samples), "theta_true": val.theta})
    write_json(run_dir / "sbi_metadata.json", {"n_eval": n_eval, "device": str(device)})


if __name__ == "__main__":
    main()
