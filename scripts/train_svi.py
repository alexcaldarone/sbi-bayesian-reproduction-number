from __future__ import annotations

import argparse
from pathlib import Path

import torch

import _bootstrap  # noqa: F401

from svisbi.io import load_batch, load_config, resolve_device, save_tensor_dict, write_json
from svisbi.models import get_model
from svisbi.vi import train_svi_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(config)
    print(f"Using device: {device}")
    run_dir = Path(args.run_dir)
    model = get_model(config["model"])
    train = load_batch(run_dir / "train.pt")
    vi = model.build_variational_family(config.get("svi", {})).to(device)
    result = train_svi_model(
        model=model,
        vi=vi,
        theta=train.theta.float().to(device),
        obs=train.obs.float().to(device),
        epochs=int(config.get("svi", {}).get("epochs", 50)),
        batch_size=int(config.get("svi", {}).get("batch_size", 64)),
        lr=float(config.get("svi", {}).get("lr", 1e-3)),
        n_particles=int(config.get("svi", {}).get("n_particles", 1)),
        grad_clip=float(config.get("svi", {}).get("grad_clip", 5.0)),
    )
    torch.save(vi.state_dict(), run_dir / "svi_state_dict.pt")
    write_json(run_dir / "svi_history.json", {"history": result.history, "device": str(device)})

    val = load_batch(run_dir / "val.pt")
    with torch.no_grad():
        latents, log_q = vi.sample_latents(
            val.obs.float().to(device),
            val.theta.float().to(device),
            n_samples=int(config.get("evaluation", {}).get("n_latent_samples", 64)),
        )
    save_tensor_dict(run_dir / "svi_val_samples.pt", {"latents": {k: v.cpu() for k, v in latents.items()}, "log_q": log_q.cpu()})


if __name__ == "__main__":
    main()
