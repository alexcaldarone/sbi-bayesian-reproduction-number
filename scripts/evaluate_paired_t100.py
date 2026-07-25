"""Paired T=100 evaluation of BayesFlow and direct conditional flow matching.

Both frozen posterior estimators see exactly the same held-out epidemic
trajectories.  The script is inference-only: it never retrains either model.
It writes the main simulated-data comparison table, per-day diagnostics, and a
small paired recovery figure suitable for the paper.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import kstest  # noqa: E402

from scripts._common import (  # noqa: E402
    REPO_ROOT,
    dump_config,
    make_results_dir,
    resolve_device,
    seed_all,
)
from sbi_bayesianreproductionnumber.evaluation.metrics import crps_per_day  # noqa: E402
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_epidemic  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.latent_process import prior_mean_curve  # noqa: E402


MODEL_COLORS = {
    "BayesFlow CNN-LSTM + MAF": "#1f77b4",
    "Direct conditional flow matching": "#d95f02",
    "BayesFlow Transformer + MAF": "#9467bd",
}
CHANNELS = ("L", "R", "log1p_I")


class CPUUnpickler(pickle.Unpickler):
    """Load a posterior pickled on CUDA into a CPU process."""

    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def _repair_legacy_embedding(posterior: object) -> None:
    estimator = getattr(posterior, "posterior_estimator", None)
    if estimator is None:
        return
    for module in estimator.modules():
        name = module.__class__.__name__
        if name == "TransformerEpidemicEmbeddingPerStep" and not hasattr(
            module, "use_latent_self_attention"
        ):
            module.use_latent_self_attention = False
        if name == "TransformerEpidemicEmbeddingPerStep":
            # Older pickles predate the explicit sequence-length attributes and
            # used non-persistent positional buffers. Recover their dimensions
            # from the learned embedding tables so the frozen checkpoint can be
            # evaluated by the current implementation.
            if not hasattr(module, "observation_length"):
                module.observation_length = int(module.d_pos_embedding.num_embeddings)
            if not hasattr(module, "n_dyn"):
                module.n_dyn = int(module.latent_pos_embedding.num_embeddings)
            if not hasattr(module, "k_m"):
                module.k_m = module.n_dyn - module.observation_length + 1
            for buffer_name, value in (
                ("_d_time", torch.arange(module.observation_length)),
                ("_latent_index", torch.arange(module.n_dyn)),
                ("_delay_bias", module._build_delay_bias(-5.0)),
            ):
                if not hasattr(module, buffer_name):
                    module.register_buffer(buffer_name, value, persistent=False)
        if name == "TransformerEpidemicEmbedding":
            if not hasattr(module, "num_summary_tokens"):
                module.num_summary_tokens = 1
            if not hasattr(module, "use_latent_self_attention"):
                module.use_latent_self_attention = False


def _checkpoint(run_or_checkpoint: str | Path, filename: str) -> Path:
    path = Path(run_or_checkpoint)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path / "checkpoints" / filename if path.is_dir() else path


def _load_bayesflow(run_or_checkpoint: str | Path, device: str):
    checkpoint = _checkpoint(run_or_checkpoint, "posterior.pkl")
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    with checkpoint.open("rb") as handle:
        posterior = CPUUnpickler(handle).load() if device == "cpu" else pickle.load(handle)
    _repair_legacy_embedding(posterior)
    posterior.posterior_estimator.to(device).eval()
    posterior._device = torch.device(device)
    return posterior, checkpoint


def _load_flow(run_or_checkpoint: str | Path, device: str):
    checkpoint = _checkpoint(run_or_checkpoint, "flow_matching_li.pt")
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    blob = torch.load(checkpoint, map_location=device, weights_only=False)
    model = LIFlowMatchingPosterior(**blob.get("ctor", {})).to(device)
    model.load_state_dict(blob["state_dict"])
    return model.eval(), checkpoint


def _simulate_shared(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(args.simulation_seed)
    n_dyn = args.T + K_m - 1
    mu = prior_mean_curve(args.mean_kind, n_dyn)
    L, I, D = [], [], []
    for _ in range(args.n_test):
        R, I_full, detections = simulate_epidemic(
            torch.zeros(2),
            args.lam0,
            T=args.T,
            observation=args.observation,
            gamma=args.gamma,
            rng=rng,
            latent="ou",
            latent_params={"phi": args.phi, "sigma": args.sigma, "mu": mu},
        )
        L.append(torch.log(R.clamp_min(1e-30)).numpy())
        I.append(I_full[K_w:].numpy())
        D.append(detections.numpy())
    return (
        np.asarray(L, dtype=np.float32),
        np.asarray(I, dtype=np.float32),
        np.asarray(D, dtype=np.float32),
    )


@torch.inference_mode()
def _sample_bayesflow(
    posterior: object, D: np.ndarray, n_post: int, device: str
) -> tuple[np.ndarray, np.ndarray]:
    draws = posterior.sample(
        (n_post,),
        x=torch.as_tensor(D, dtype=torch.float32, device=device),
        show_progress_bars=False,
    ).detach().cpu().numpy()
    n_dyn = D.size + K_m - 1
    if draws.shape[1] < 2 * n_dyn:
        raise ValueError(
            f"BayesFlow target width is {draws.shape[1]}, expected at least {2 * n_dyn}"
        )
    return draws[:, :n_dyn], np.expm1(draws[:, n_dyn:2 * n_dyn]).clip(min=0.0)


@torch.inference_mode()
def _sample_flow(
    model: LIFlowMatchingPosterior,
    D: np.ndarray,
    n_post: int,
    n_steps: int,
    sample_batch: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    L, I = model.sample(
        torch.as_tensor(D, dtype=torch.float32, device=device),
        n_post,
        n_steps=n_steps,
        max_batch=sample_batch,
    )
    return L.cpu().numpy(), I.cpu().numpy()


def _channel_values(
    L_true: np.ndarray,
    I_true: np.ndarray,
    L_samples: np.ndarray,
    I_samples: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "L": (L_true, L_samples),
        "R": (np.exp(L_true), np.exp(L_samples)),
        "log1p_I": (np.log1p(I_true), np.log1p(I_samples.clip(min=0.0))),
    }


def _case_metrics(truth: np.ndarray, samples: np.ndarray) -> dict[str, np.ndarray]:
    q025, q05, median, q95, q975 = np.quantile(
        samples, [0.025, 0.05, 0.5, 0.95, 0.975], axis=0
    )
    return {
        "truth": truth,
        "median": median,
        "squared_error": (median - truth) ** 2,
        "crps": crps_per_day(truth[None, :], samples[None, :, :])[0],
        "coverage90": ((q05 <= truth) & (truth <= q95)).astype(float),
        "coverage95": ((q025 <= truth) & (truth <= q975)).astype(float),
        "width90": q95 - q05,
        "width95": q975 - q025,
        "rank": (samples < truth[None, :]).sum(axis=0),
    }


def _aggregate(
    accumulator: dict[tuple[str, str], dict[str, list[np.ndarray]]], n_post: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows, daily_rows = [], []
    for (model, channel), values in accumulator.items():
        stacked = {key: np.stack(items) for key, items in values.items()}
        rank_u = (stacked["rank"].reshape(-1) + 0.5) / (n_post + 1.0)
        summary_rows.append({
            "model": model,
            "channel": channel,
            "n_test": int(stacked["truth"].shape[0]),
            "n_post": n_post,
            "T": int(stacked["truth"].shape[1] - K_m + 1),
            "rmse_median": float(np.sqrt(stacked["squared_error"].mean())),
            "crps": float(stacked["crps"].mean()),
            "coverage90": float(stacked["coverage90"].mean()),
            "coverage95": float(stacked["coverage95"].mean()),
            "width90": float(stacked["width90"].mean()),
            "width95": float(stacked["width95"].mean()),
            "rank_ks": float(kstest(rank_u, "uniform").statistic),
        })
        n_dyn = stacked["truth"].shape[1]
        for day in range(n_dyn):
            daily_rows.append({
                "model": model,
                "channel": channel,
                "day": day,
                "rmse_median": float(np.sqrt(stacked["squared_error"][:, day].mean())),
                "crps": float(stacked["crps"][:, day].mean()),
                "coverage90": float(stacked["coverage90"][:, day].mean()),
                "coverage95": float(stacked["coverage95"][:, day].mean()),
                "width90": float(stacked["width90"][:, day].mean()),
                "width95": float(stacked["width95"][:, day].mean()),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(daily_rows)


def _plot_metric_summary(summary: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    panels = (
        ("rmse_median", "posterior-median RMSE", None),
        ("coverage90", "empirical 90% coverage", 0.9),
        ("crps", "CRPS", None),
    )
    x = np.arange(len(CHANNELS), dtype=float)
    width = 0.36
    models = summary["model"].drop_duplicates().tolist()
    for model_index, model in enumerate(models):
        block = summary.set_index(["model", "channel"]).loc[model]
        offset = (model_index - 0.5) * width
        for ax, (column, ylabel, reference) in zip(axes, panels):
            ax.bar(
                x + offset,
                [block.loc[channel, column] for channel in CHANNELS],
                width=width,
                color=MODEL_COLORS[model],
                alpha=0.88,
                label=model,
            )
            if reference is not None:
                ax.axhline(reference, color="#444444", ls=":", lw=1)
            ax.set_xticks(x, [r"$L$", r"$R_e$", r"$\log(1+I)$"])
            ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=7.5)
    fig.suptitle("Paired held-out evaluation at T=100")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_recovery(examples: dict[str, list[dict[str, np.ndarray]]], out: Path) -> None:
    n_cases = len(next(iter(examples.values())))
    n_models = len(examples)
    fig, axes = plt.subplots(
        n_models, n_cases, figsize=(5.4 * n_cases, 3.6 * n_models), squeeze=False
    )
    for row, (model, cases) in enumerate(examples.items()):
        for col, case in enumerate(cases):
            ax = axes[row, col]
            samples = np.exp(case["L_samples"])
            truth = np.exp(case["L_true"])
            q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
            days = np.arange(truth.size)
            color = MODEL_COLORS[model]
            ax.fill_between(days, q05, q95, color=color, alpha=0.20)
            ax.plot(days, q50, color=color, lw=1.6, label="posterior median")
            ax.plot(days, truth, color="#202020", lw=1.2, label="simulated truth")
            ax.set_title(f"held-out epidemic {col + 1}")
            ax.set_ylabel(f"{model}\n$R_{{e,t}}$")
            ax.set_xlabel("latent day")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Paired posterior recovery on the same T=100 epidemics")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> Path:
    if args.T != 100:
        raise ValueError("this primary paired evaluator is intentionally fixed at T=100")
    seed_all(args.seed)
    device = resolve_device(args.device)
    requested = {item.strip() for item in args.models.split(",") if item.strip()}
    allowed = {"bayesflow", "flow_matching", "transformer"}
    unknown = requested.difference(allowed)
    if not requested or unknown:
        raise ValueError(
            f"--models must be a comma-separated subset of {sorted(allowed)}; "
            f"got {sorted(requested)}"
        )

    bayesflow = None
    bayesflow_checkpoint = None
    if "bayesflow" in requested:
        bayesflow, bayesflow_checkpoint = _load_bayesflow(args.bayesflow_run, device)
    flow = None
    flow_checkpoint = None
    if "flow_matching" in requested:
        flow, flow_checkpoint = _load_flow(args.flow_matching_run, device)
    transformer = None
    transformer_checkpoint = None
    if "transformer" in requested:
        if not args.bayesflow_transformer_run:
            raise ValueError(
                "--bayesflow-transformer-run is required when --models includes transformer"
            )
        transformer, transformer_checkpoint = _load_bayesflow(
            args.bayesflow_transformer_run, device
        )
    L_true, I_true, D = _simulate_shared(args)

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else make_results_dir(root="results/paired_t100", suffix=args.tag or "comparison")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    accum = defaultdict(lambda: defaultdict(list))
    active_models = []
    if bayesflow is not None:
        active_models.append("BayesFlow CNN-LSTM + MAF")
    if flow is not None:
        active_models.append("Direct conditional flow matching")
    if transformer is not None:
        active_models.append("BayesFlow Transformer + MAF")
    examples: dict[str, list[dict[str, np.ndarray]]] = {
        model: [] for model in active_models
    }
    for case in range(args.n_test):
        model_samples = {}
        if bayesflow is not None:
            torch.manual_seed(args.posterior_seed + case)
            model_samples["BayesFlow CNN-LSTM + MAF"] = _sample_bayesflow(
                bayesflow, D[case], args.n_post, device
            )
        if flow is not None:
            torch.manual_seed(args.posterior_seed + 100_000 + case)
            model_samples["Direct conditional flow matching"] = _sample_flow(
                flow,
                D[case],
                args.n_post,
                args.n_ode_steps,
                args.sample_batch,
                device,
            )
        if transformer is not None:
            torch.manual_seed(args.posterior_seed + 200_000 + case)
            model_samples["BayesFlow Transformer + MAF"] = (
                _sample_bayesflow(transformer, D[case], args.n_post, device)
            )
        for model, (L_samples, I_samples) in model_samples.items():
            for channel, (truth, samples) in _channel_values(
                L_true[case], I_true[case], L_samples, I_samples
            ).items():
                metrics = _case_metrics(truth, samples)
                for key, value in metrics.items():
                    accum[(model, channel)][key].append(value)
            if case < args.n_examples:
                examples[model].append({
                    "L_true": L_true[case],
                    "L_samples": L_samples,
                })
        print(f"paired posterior {case + 1}/{args.n_test}")

    summary, daily = _aggregate(accum, args.n_post)
    if args.base_summary:
        base = pd.read_csv(args.base_summary)
        replacement_keys = set(zip(summary["model"], summary["channel"]))
        keep = [
            (model, channel) not in replacement_keys
            for model, channel in zip(base["model"], base["channel"])
        ]
        summary = pd.concat([base.loc[keep], summary], ignore_index=True)
    summary.to_csv(out_dir / "paired_t100_summary.csv", index=False)
    daily.to_csv(out_dir / "paired_t100_per_day.csv", index=False)
    np.savez_compressed(
        out_dir / "paired_t100_shared_test_set.npz",
        L_true=L_true,
        I_true=I_true,
        D=D,
    )
    _plot_metric_summary(summary, out_dir / "figures" / "paired_t100_metrics")
    _plot_recovery(examples, out_dir / "figures" / "paired_t100_recovery")
    dump_config(
        out_dir,
        vars(args),
        extras={
            "bayesflow_checkpoint": str(bayesflow_checkpoint),
            "flow_matching_checkpoint": str(flow_checkpoint),
            "bayesflow_transformer_checkpoint": (
                str(transformer_checkpoint) if transformer_checkpoint else None
            ),
            "sample_semantics": "joint posterior draws within each T=100 epidemic",
        },
    )
    print(f"paired T=100 artifacts -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bayesflow-run",
        default="results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf",
    )
    parser.add_argument(
        "--flow-matching-run",
        default="results/2026-07-12-1745-flow-matching-ou-li-6837651",
    )
    parser.add_argument(
        "--bayesflow-transformer-run",
        default="",
        help=("optional completed Transformer BayesFlow run; when supplied, "
              "it is evaluated on the same paired test set and added to the table"),
    )
    parser.add_argument(
        "--models",
        default="bayesflow,flow_matching",
        help=("comma-separated models to evaluate: bayesflow, flow_matching, "
              "transformer; use transformer alone to avoid recomputing existing rows"),
    )
    parser.add_argument(
        "--base-summary",
        default="",
        help=("optional existing paired_t100_summary.csv whose non-overlapping rows "
              "are retained in the output table"),
    )
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-post", type=int, default=2000)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--sample-batch", type=int, default=128)
    parser.add_argument("--phi", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--mean-kind", choices=("flat", "smooth"), default="smooth")
    parser.add_argument("--lam0", type=float, default=300.0)
    parser.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--simulation-seed", type=int, default=50_000)
    parser.add_argument("--posterior-seed", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-examples", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tag", default="")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.observation == "negbin" and args.gamma is None:
        parser.error("--gamma is required with --observation negbin")
    if args.n_test < 1 or args.n_post < 2 or args.n_ode_steps < 1:
        parser.error("require n-test >= 1, n-post >= 2, and n-ode-steps >= 1")
    if args.smoke:
        args.n_test = min(args.n_test, 2)
        args.n_post = min(args.n_post, 4)
        args.n_ode_steps = 1
        args.sample_batch = min(args.sample_batch, 4)
        args.n_examples = min(args.n_examples, args.n_test)
    run(args)


if __name__ == "__main__":
    main()
