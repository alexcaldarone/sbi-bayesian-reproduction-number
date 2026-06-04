from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

import _bootstrap  # noqa: F401

from svisbi.metrics import coverage, interval_score, rmse, summarize_samples
from svisbi.models import get_model


def resolve_device(name: str) -> torch.device:
    requested = name.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def finite_history(history: list[dict[str, float]]) -> bool:
    return bool(history) and all(math.isfinite(float(value)) for row in history for value in row.values())


def per_item_summary(samples: dict[str, torch.Tensor], truth: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    per_item: list[dict[str, dict[str, float]]] = []
    batch = next(iter(truth.values())).shape[0]
    for i in range(batch):
        sample_i = {key: value[:, i] for key, value in samples.items()}
        truth_i = {key: value[i] for key, value in truth.items()}
        per_item.append(summarize_samples(sample_i, truth_i))
    out: dict[str, dict[str, list[float]]] = {}
    for item in per_item:
        for latent, metrics in item.items():
            out.setdefault(latent, {})
            for metric, value in metrics.items():
                out[latent].setdefault(metric, []).append(float(value))
    return {
        latent: {metric: sum(values) / max(len(values), 1) for metric, values in metrics.items()}
        for latent, metrics in out.items()
    }


def path_metrics(samples: torch.Tensor, truth: torch.Tensor) -> dict[str, float]:
    return {
        "coverage_mean": float(coverage(samples, truth).mean()),
        "rmse": float(rmse(samples, truth)),
        "interval_score": float(interval_score(samples, truth).mean()),
        "interval_width": float((torch.quantile(samples.float(), 0.95, dim=0) - torch.quantile(samples.float(), 0.05, dim=0)).mean()),
    }


def late_window_summary(
    samples: dict[str, torch.Tensor],
    truth: dict[str, torch.Tensor],
    late_window: int,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, list[float]]] = {}
    for latent in ("L", "R", "I"):
        if latent not in samples or latent not in truth:
            continue
        sample_all = samples[latent]
        truth_all = truth[latent]
        width = min(late_window, truth_all.shape[-1])
        for i in range(truth_all.shape[0]):
            metrics = path_metrics(sample_all[:, i, -width:], truth_all[i, -width:])
            out.setdefault(latent, {})
            for metric, value in metrics.items():
                out[latent].setdefault(metric, []).append(float(value))
    return {
        latent: {metric: sum(values) / max(len(values), 1) for metric, values in metrics.items()}
        for latent, metrics in out.items()
    }


def functional_checks(
    model,
    history: list[dict[str, float]],
    samples: dict[str, torch.Tensor],
    log_q: torch.Tensor,
    obs: torch.Tensor,
    theta: torch.Tensor,
) -> dict[str, bool]:
    checks: dict[str, bool] = {
        "finite_history": finite_history(history),
        "finite_log_q": bool(torch.isfinite(log_q).all()),
        "finite_latents": all(bool(torch.isfinite(value).all()) for value in samples.values()),
    }
    try:
        parts = model.log_prob_relaxed(samples, obs, theta)
        checks["finite_log_prob"] = bool(torch.isfinite(parts.total).all())
    except Exception:
        checks["finite_log_prob"] = False
    a_det = samples.get("A_detection")
    a_inf = samples.get("A")
    inf = samples.get("I")
    if a_det is None:
        checks["allocation_sums_observed"] = False
    else:
        checks["allocation_sums_observed"] = bool(torch.allclose(a_det.sum(-1), obs.unsqueeze(0), atol=1e-4))
    if a_inf is None or inf is None:
        checks["infection_bounds_allocation"] = False
    else:
        checks["infection_bounds_allocation"] = bool(torch.all(inf >= a_inf.sum(-1) - 1e-5))
    return checks


def train_svi_with_progress(
    model,
    vi,
    theta: torch.Tensor,
    obs: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    n_particles: int,
    grad_clip: float,
    label: str,
    show_progress: bool,
) -> list[dict[str, float]]:
    opt = torch.optim.Adam(vi.parameters(), lr=lr)
    n = theta.shape[0]
    history: list[dict[str, float]] = []
    epoch_iter = range(epochs)
    if show_progress:
        epoch_iter = tqdm(epoch_iter, total=epochs, desc=f"train {label}", unit="epoch", dynamic_ncols=True)
    for _ in epoch_iter:
        perm = torch.randperm(n, device=theta.device)
        sums: dict[str, float] = {}
        count = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            latents, log_q = vi.sample_latents(obs[idx], theta[idx], n_particles)
            parts = model.log_prob_relaxed(latents, obs[idx], theta[idx])
            elbo = (parts.total - log_q).mean()
            loss = -elbo
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vi.parameters(), grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            bsz = idx.numel()
            count += bsz
            sums["elbo"] = sums.get("elbo", 0.0) + float(elbo.detach().cpu()) * bsz
            sums["log_q"] = sums.get("log_q", 0.0) + float(log_q.mean().detach().cpu()) * bsz
            for name, value in parts.parts.items():
                sums[name] = sums.get(name, 0.0) + float(value.mean().detach().cpu()) * bsz
        row = {key: value / max(count, 1) for key, value in sums.items()}
        history.append(row)
        if show_progress and hasattr(epoch_iter, "set_postfix"):
            epoch_iter.set_postfix(
                {
                    "elbo": f"{row.get('elbo', float('nan')):.2f}",
                    "log_q": f"{row.get('log_q', float('nan')):.2f}",
                }
            )
    return history


def train_and_evaluate(
    family: str,
    model,
    train,
    test,
    args: argparse.Namespace,
    device: torch.device,
    seed_offset: int,
) -> dict[str, Any]:
    torch.manual_seed(args.seed + seed_offset)
    config: dict[str, Any] = {
        "family": family,
        "hidden_dim": args.hidden_dim,
    }
    if family == "neural_message_passing":
        config["n_message_rounds"] = args.n_message_rounds
        config["time_embedding_dim"] = args.time_embedding_dim
    vi = model.build_variational_family(config).to(device)
    history = train_svi_with_progress(
        model=model,
        vi=vi,
        theta=train.theta.float().to(device),
        obs=train.obs.float().to(device),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_particles=args.n_particles,
        grad_clip=args.grad_clip,
        label=family,
        show_progress=not args.no_progress,
    )
    with torch.no_grad():
        latents, log_q = vi.sample_latents(
            test.obs.float().to(device),
            test.theta.float().to(device),
            n_samples=args.n_eval_samples,
        )
        samples = {key: value.cpu() for key, value in model.summarize_latents(latents).items()}
    log_q_cpu = log_q.cpu()
    truth = model.latent_truth(test)
    checks = functional_checks(model, history, samples, log_q_cpu, test.obs.float(), test.theta.float())
    return {
        "family": family,
        "history": history,
        "checks": checks,
        "metrics": per_item_summary(samples, truth),
        "late_metrics": late_window_summary(samples, truth, late_window=args.late_window or args.km),
        "samples": samples,
        "log_q": log_q_cpu,
    }


def classify_verdict(baseline: dict[str, Any], candidate: dict[str, Any], margin: float, worsen_tol: float) -> str:
    if not all(baseline["checks"].values()) or not all(candidate["checks"].values()):
        return "failed"
    base_late_i = baseline["late_metrics"].get("I", {})
    cand_late_i = candidate["late_metrics"].get("I", {})
    base_rmse = float(base_late_i.get("rmse", float("inf")))
    cand_rmse = float(cand_late_i.get("rmse", float("inf")))
    base_cov = float(base_late_i.get("coverage_mean", 0.0))
    cand_cov = float(cand_late_i.get("coverage_mean", 0.0))

    materially_worse = False
    for latent in ("L", "R", "I"):
        base = baseline["metrics"].get(latent, {})
        cand = candidate["metrics"].get(latent, {})
        if "rmse" in base and "rmse" in cand and float(cand["rmse"]) > float(base["rmse"]) * (1.0 + worsen_tol):
            materially_worse = True
        if "coverage_mean" in base and "coverage_mean" in cand and float(cand["coverage_mean"]) + worsen_tol < float(base["coverage_mean"]):
            materially_worse = True

    improved_rmse = cand_rmse < base_rmse * (1.0 - margin)
    improved_cov = cand_cov > base_cov + margin
    if (improved_rmse or improved_cov) and not materially_worse:
        return "improved"
    if materially_worse:
        return "regressed"
    return "neutral"


def jsonable_run(run: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in run.items() if key not in {"samples", "log_q"}}


def write_outputs(
    out_dir: Path,
    args: argparse.Namespace,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    verdict: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "verdict": verdict,
        "config": vars(args),
        "baseline": jsonable_run(baseline),
        "candidate": jsonable_run(candidate),
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(out_dir / "metrics_table.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["family", "window", "latent", "metric", "value"])
        writer.writeheader()
        for run in (baseline, candidate):
            for window, metrics_by_latent in (("full", run["metrics"]), ("late", run["late_metrics"])):
                for latent, metrics in metrics_by_latent.items():
                    for metric, value in metrics.items():
                        writer.writerow(
                            {
                                "family": run["family"],
                                "window": window,
                                "latent": latent,
                                "metric": metric,
                                "value": value,
                            }
                        )
    if args.save_samples:
        torch.save({"samples": baseline["samples"], "log_q": baseline["log_q"]}, out_dir / "baseline_samples.pt")
        torch.save({"samples": candidate["samples"], "log_q": candidate["log_q"]}, out_dir / "candidate_samples.pt")


def print_summary(out_dir: Path, baseline: dict[str, Any], candidate: dict[str, Any], verdict: str) -> None:
    print(f"Run directory: {out_dir}")
    print(f"Verdict: {verdict}")
    for run in (baseline, candidate):
        print(f"\n{run['family']}")
        for latent in ("L", "R", "I"):
            full = run["metrics"].get(latent, {})
            late = run["late_metrics"].get(latent, {})
            if not full:
                continue
            print(
                f"  {latent}: coverage={full.get('coverage_mean', float('nan')):.3f}, "
                f"rmse={full.get('rmse', float('nan')):.3f}, "
                f"late_coverage={late.get('coverage_mean', float('nan')):.3f}, "
                f"late_rmse={late.get('rmse', float('nan')):.3f}"
            )
        failed = [name for name, ok in run["checks"].items() if not ok]
        if failed:
            print(f"  failed checks: {', '.join(failed)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare epidemic relaxed AR VI with neural message passing VI.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--time-steps", type=int, default=63)
    parser.add_argument("--kw", type=int, default=12)
    parser.add_argument("--km", type=int, default=28)
    parser.add_argument("--p-detect", type=float, default=0.9)
    parser.add_argument("--i-init-mean", type=float, default=30.0)
    parser.add_argument("--r0-low", type=float, default=0.6)
    parser.add_argument("--r0-high", type=float, default=1.6)
    parser.add_argument("--tau-low", type=float, default=0.005)
    parser.add_argument("--tau-high", type=float, default=0.04)
    parser.add_argument("--r-low", type=float, default=0.1)
    parser.add_argument("--r-high", type=float, default=4.0)
    parser.add_argument("--sigma0", type=float, default=0.15)
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-message-rounds", type=int, default=4)
    parser.add_argument("--time-embedding-dim", type=int, default=16)
    parser.add_argument("--n-particles", type=int, default=2)
    parser.add_argument("--n-eval-samples", type=int, default=128)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--late-window", type=int, default=0)
    parser.add_argument("--improvement-margin", type=float, default=0.02)
    parser.add_argument("--worsen-tolerance", type=float, default=0.05)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    model = get_model(
        {
            "name": "epidemic_relaxed_multinomial",
            "time_steps": args.time_steps,
            "kw": args.kw,
            "km": args.km,
            "p_detect": args.p_detect,
            "i_init_mean": args.i_init_mean,
            "r0_bounds": [args.r0_low, args.r0_high],
            "tau_bounds": [args.tau_low, args.tau_high],
            "r_bounds": [args.r_low, args.r_high],
            "sigma0": args.sigma0,
        }
    )
    train = model.simulate(model.sample_theta(args.n_train), seed=args.seed)
    test = model.simulate(model.sample_theta(args.n_test), seed=args.seed + 1)

    baseline = train_and_evaluate("relaxed_ar", model, train, test, args, device, seed_offset=10)
    candidate = train_and_evaluate("neural_message_passing", model, train, test, args, device, seed_offset=20)
    verdict = classify_verdict(baseline, candidate, args.improvement_margin, args.worsen_tolerance)

    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    out_dir = Path(args.results_root) / f"{stamp}-epidemic_nmp_test"
    write_outputs(out_dir, args, baseline, candidate, verdict)
    print_summary(out_dir, baseline, candidate, verdict)

    if verdict == "failed" or (args.strict and verdict == "regressed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
