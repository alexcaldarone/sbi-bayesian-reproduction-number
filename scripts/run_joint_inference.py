from __future__ import annotations

import argparse
from pathlib import Path

import torch

import _bootstrap  # noqa: F401

from svisbi.io import load_batch, load_config, resolve_device, save_tensor_dict
from svisbi.models import get_model


def choose_theta(
    mode: str,
    model,
    posterior,
    obs_i: torch.Tensor,
    true_i: torch.Tensor,
    n_theta: int,
    device: torch.device,
) -> torch.Tensor:
    if mode == "true":
        return true_i.to(device).unsqueeze(0).expand(n_theta, -1).clone()
    if mode == "prior":
        return model.sample_theta(n_theta, device=device)
    if mode == "sbi_mean":
        draws = posterior.sample((max(n_theta, 64),), x=obs_i.float(), show_progress_bars=False).cpu()
        return draws.mean(0, keepdim=True).expand(n_theta, -1).clone().to(device)
    if mode == "sbi_samples":
        return posterior.sample((n_theta,), x=obs_i.float(), show_progress_bars=False).to(device)
    raise ValueError(f"Unknown theta mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--theta-mode", default="sbi_samples", choices=["true", "prior", "sbi_mean", "sbi_samples"])
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(config)
    print(f"Using device: {device}")
    run_dir = Path(args.run_dir)
    model = get_model(config["model"])
    vi = model.build_variational_family(config.get("svi", {})).to(device)
    vi.load_state_dict(torch.load(run_dir / "svi_state_dict.pt", map_location="cpu", weights_only=False))
    vi.eval()
    posterior = None
    if args.theta_mode in {"sbi_samples", "sbi_mean"}:
        posterior = torch.load(run_dir / "sbi_posterior.pt", map_location=device, weights_only=False)
    batch = load_batch(run_dir / f"{args.split}.pt")
    n_theta = int(config.get("evaluation", {}).get("n_theta_samples", 64))
    n_lat = int(config.get("evaluation", {}).get("n_latent_per_theta", 4))
    all_samples: dict[str, list[torch.Tensor]] = {}
    theta_samples = []
    with torch.no_grad():
        for i in range(batch.obs.shape[0]):
            obs_i = batch.obs[i].float().to(device)
            th = choose_theta(args.theta_mode, model, posterior, obs_i, batch.theta[i], n_theta, device)
            theta_samples.append(th.cpu())
            obs_rep = obs_i.unsqueeze(0).expand(n_theta, -1)
            latents, _ = vi.sample_latents(obs_rep, th.float(), n_samples=n_lat)
            for key, value in model.summarize_latents(latents).items():
                flat = value.permute(1, 0, *range(2, value.ndim)).reshape(n_theta * n_lat, *value.shape[2:]).cpu()
                all_samples.setdefault(key, []).append(flat)
    packed = {k: torch.stack(v) for k, v in all_samples.items()}
    save_tensor_dict(
        run_dir / f"joint_{args.split}_{args.theta_mode}.pt",
        {"samples": packed, "theta_samples": torch.stack(theta_samples), "theta_mode": args.theta_mode},
    )


if __name__ == "__main__":
    main()
