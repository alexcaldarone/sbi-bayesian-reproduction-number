#!/usr/bin/env python3
"""Evaluate one fixed-horizon checkpoint on its frozen test set."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import kstest
import torch

from scripts._common import REPO_ROOT, resolve_device, seed_all
from scripts._horizon_scaling_common import (
    hardware_metadata,
    load_metadata,
    load_split,
    validate_split_geometry,
)
from scripts._posterior_models import LoadedModel, load_model
from sbi_bayesianreproductionnumber.evaluation.metrics import crps_per_day
from sbi_bayesianreproductionnumber.simulator.constants import K_m
from sbi_bayesianreproductionnumber.simulator.data import load_ch_range, stl_smooth


TARGETS = ("L", "log1p_I")
REGIONS = ("whole", "nowcast")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--method", choices=("bayesflow", "cfm"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-post", type=int, default=1000)
    parser.add_argument("--n-ode-steps", type=int, default=100)
    parser.add_argument("--sample-batch", type=int, default=0)
    parser.add_argument("--timing-datasets", type=int, default=25)
    parser.add_argument("--timing-repetitions", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--swiss", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--swiss-csv", type=Path,
        default=REPO_ROOT / "data" / "raw" / "COVID19Cases_geoRegion_July14.csv",
    )
    parser.add_argument("--swiss-start", default="2020-08-31")
    parser.add_argument("--swiss-end", default="2021-07-04")
    parser.add_argument("--save-examples", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.n_post < 2 or args.n_ode_steps < 1:
        parser.error("--n-post must be >=2 and --n-ode-steps must be positive")
    if args.smoke:
        args.n_post = min(args.n_post, 4)
        args.n_ode_steps = min(args.n_ode_steps, 2)
        args.timing_datasets = 1
        args.timing_repetitions = 1
        args.save_examples = min(args.save_examples, 2)
        args.swiss = False
    return args


def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def automatic_sample_batch(T: int) -> int:
    if T <= 100:
        return 128
    if T <= 200:
        return 64
    if T <= 308:
        return 32
    if T <= 400:
        return 16
    if T <= 500:
        return 8
    if T <= 750:
        return 4
    return 2


@torch.inference_mode()
def sample_one(
    loaded: LoadedModel,
    D: torch.Tensor,
    *,
    n_post: int,
    n_ode_steps: int,
    sample_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    D = torch.as_tensor(D, dtype=torch.float32, device=loaded.device)
    if loaded.observation_length != D.numel():
        raise ValueError(
            f"checkpoint expects T={loaded.observation_length}, got T={D.numel()}"
        )
    if loaded.kind == "flow_matching":
        L, I = loaded.obj.sample(
            D, n_post, n_steps=n_ode_steps, max_batch=sample_batch
        )
    else:
        draws = loaded.obj.sample((n_post,), x=D, show_progress_bars=False)
        L = draws[:, : loaded.n_dyn]
        I = torch.expm1(draws[:, loaded.n_dyn :]).clamp(min=0.0)
    return L.detach().cpu().numpy(), I.detach().cpu().numpy()


def case_metrics(truth: np.ndarray, samples: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(samples)
    nonfinite_rate = float(1.0 - finite.mean())
    if not finite.all() or not np.isfinite(truth).all():
        return {
            "mse": float("nan"),
            "crps": float("nan"),
            "coverage90": float("nan"),
            "width90": float("nan"),
            "nonfinite_rate": nonfinite_rate,
        }
    median = np.median(samples, axis=0)
    lower, upper = np.quantile(samples, [0.05, 0.95], axis=0)
    return {
        "mse": float(np.mean((median - truth) ** 2)),
        "crps": float(crps_per_day(truth[None, :], samples[None, :, :]).mean()),
        "coverage90": float(np.mean((lower <= truth) & (truth <= upper))),
        "width90": float(np.mean(upper - lower)),
        "nonfinite_rate": nonfinite_rate,
    }


def _status_label(test: dict[str, torch.Tensor], index: int) -> str:
    if bool(test["nonfinite"][index]):
        return "nonfinite"
    if bool(test["capped"][index]):
        return "capped"
    if bool(test["extinct"][index]):
        return "extinct"
    return "regular"


def example_indices(test: dict[str, torch.Tensor], n: int) -> set[int]:
    if n <= 0:
        return set()
    regular = torch.where(test["regular"])[0].numpy()
    candidates = regular if regular.size >= n else np.arange(test["D"].shape[0])
    positions = np.linspace(0, len(candidates) - 1, min(n, len(candidates))).round().astype(int)
    return {int(candidates[position]) for position in positions}


def aggregate_run(
    rows: pd.DataFrame,
    ranks: dict[str, np.ndarray],
    *,
    n_post: int,
) -> pd.DataFrame:
    output = []
    strata = {
        "all": np.ones(len(rows), dtype=bool),
        "regular": rows["status"].eq("regular").to_numpy(),
        "extinct": rows["extinct"].to_numpy(dtype=bool),
        "capped": rows["capped"].to_numpy(dtype=bool),
    }
    for (target, region), group in rows.groupby(["target", "region"], sort=False):
        group_indices = group.index.to_numpy()
        for stratum, global_mask in strata.items():
            selected = group[global_mask[group_indices]]
            valid = selected.dropna(subset=["mse", "crps", "coverage90", "width90"])
            rank_key = f"{target}_{region}"
            rank_values = ranks[rank_key]
            case_ids = valid["epidemic_id"].to_numpy(dtype=int)
            selected_ranks = rank_values[case_ids].reshape(-1) if case_ids.size else np.array([])
            ks = kstest(selected_ranks / n_post, "uniform") if selected_ranks.size else None
            output.append({
                "method": group["method"].iloc[0],
                "T": int(group["T"].iloc[0]),
                "training_seed": int(group["training_seed"].iloc[0]),
                "target": target,
                "region": region,
                "stratum": stratum,
                "n_epidemics": int(len(selected)),
                "n_valid": int(len(valid)),
                "rmse": float(np.sqrt(valid["mse"].mean())) if len(valid) else float("nan"),
                "crps": float(valid["crps"].mean()) if len(valid) else float("nan"),
                "coverage90": float(valid["coverage90"].mean()) if len(valid) else float("nan"),
                "width90": float(valid["width90"].mean()) if len(valid) else float("nan"),
                "nonfinite_rate": float(selected["nonfinite_rate"].mean()) if len(selected) else float("nan"),
                "ks_distance": float(ks.statistic) if ks is not None else float("nan"),
                "ks_pvalue": float(ks.pvalue) if ks is not None else float("nan"),
            })
    return pd.DataFrame(output)


def benchmark_inference(
    loaded: LoadedModel,
    detections: torch.Tensor,
    *,
    n_post: int,
    n_ode_steps: int,
    sample_batch: int,
    repetitions: int,
) -> pd.DataFrame:
    sample_one(
        loaded,
        detections[0],
        n_post=min(2, n_post),
        n_ode_steps=n_ode_steps,
        sample_batch=min(sample_batch, 2),
    )
    synchronize(loaded.device)
    records = []
    for repetition in range(1, repetitions + 1):
        synchronize(loaded.device)
        started = time.perf_counter()
        for D in detections:
            sample_one(
                loaded,
                D,
                n_post=n_post,
                n_ode_steps=n_ode_steps,
                sample_batch=sample_batch,
            )
        synchronize(loaded.device)
        seconds = time.perf_counter() - started
        records.append({
            "repetition": repetition,
            "total_seconds": seconds,
            "seconds_per_dataset": seconds / len(detections),
        })
        print(f"timing repetition {repetition}/{repetitions}: {seconds:.3f} s")
    return pd.DataFrame(records)


def evaluate_swiss(
    loaded: LoadedModel,
    args: argparse.Namespace,
    out_dir: Path,
    sample_batch: int,
) -> None:
    start = date.fromisoformat(args.swiss_start)
    end = date.fromisoformat(args.swiss_end)
    dates, raw = load_ch_range(args.swiss_csv, start, end)
    if len(dates) != loaded.observation_length:
        raise ValueError(
            f"Swiss range has T={len(dates)}, checkpoint expects T={loaded.observation_length}"
        )
    smooth, method = stl_smooth(raw)
    smooth = smooth.clamp_min(0.0)
    L, I = sample_one(
        loaded,
        smooth,
        n_post=args.n_post,
        n_ode_steps=args.n_ode_steps,
        sample_batch=sample_batch,
    )
    latent_dates = [start - timedelta(days=K_m - 1) + timedelta(days=index)
                    for index in range(loaded.n_dyn)]
    payload = {
        "date": [str(day) for day in latent_dates],
        "L_q05": np.quantile(L, 0.05, axis=0),
        "L_q50": np.quantile(L, 0.50, axis=0),
        "L_q95": np.quantile(L, 0.95, axis=0),
        "R_q05": np.quantile(np.exp(L), 0.05, axis=0),
        "R_q50": np.quantile(np.exp(L), 0.50, axis=0),
        "R_q95": np.quantile(np.exp(L), 0.95, axis=0),
        "I_q05": np.quantile(I, 0.05, axis=0),
        "I_q50": np.quantile(I, 0.50, axis=0),
        "I_q95": np.quantile(I, 0.95, axis=0),
    }
    pd.DataFrame(payload).to_csv(out_dir / "swiss_quantiles.csv", index=False)
    np.savez_compressed(
        out_dir / "swiss_posterior.npz",
        L=L,
        I=I,
        D_raw=raw.numpy(),
        D_smoothed=smooth.numpy(),
    )
    (out_dir / "swiss_metadata.json").write_text(json.dumps({
        "start": str(start),
        "end": str(end),
        "T": len(dates),
        "preprocessing": method,
        "training_seed": args.training_seed,
        "method": args.method,
    }, indent=2))


def run(args: argparse.Namespace) -> Path:
    seed_all(args.seed)
    device = resolve_device(args.device)
    out_dir = args.output_dir.resolve()
    complete = out_dir / "completed.flag"
    if args.resume and complete.exists():
        print(f"evaluation already complete: {out_dir}")
        return out_dir
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.dataset)
    test = load_split(args.dataset, "test")
    validate_split_geometry(test, metadata)
    T = int(metadata["T"])
    n_dyn = int(metadata["n_dyn"])
    kind = "discrete_nf" if args.method == "bayesflow" else "flow_matching"
    loaded = load_model(kind, str(args.checkpoint), device, n_steps=args.n_ode_steps)
    if loaded.observation_length != T or loaded.n_dyn != n_dyn:
        raise ValueError(
            f"checkpoint geometry T={loaded.observation_length}, n_dyn={loaded.n_dyn} "
            f"does not match dataset T={T}, n_dyn={n_dyn}"
        )
    sample_batch = args.sample_batch or automatic_sample_batch(T)

    rows = []
    rank_store = {
        f"{target}_{region}": np.zeros(
            (test["D"].shape[0], n_dyn if region == "whole" else min(K_m, n_dyn)),
            dtype=np.int32,
        )
        for target in TARGETS
        for region in REGIONS
    }
    selected_examples = example_indices(test, args.save_examples)
    for index in range(test["D"].shape[0]):
        L_samples, I_samples = sample_one(
            loaded,
            test["D"][index],
            n_post=args.n_post,
            n_ode_steps=args.n_ode_steps,
            sample_batch=sample_batch,
        )
        truth = {
            "L": test["L"][index].numpy(),
            "log1p_I": np.log1p(test["I"][index].numpy().clip(min=0.0)),
        }
        samples = {
            "L": L_samples,
            "log1p_I": np.log1p(I_samples.clip(min=0.0)),
        }
        status = _status_label(test, index)
        for target in TARGETS:
            for region in REGIONS:
                sl = slice(None) if region == "whole" else slice(-K_m, None)
                truth_region = truth[target][sl]
                sample_region = samples[target][:, sl]
                rank_store[f"{target}_{region}"][index] = (
                    sample_region < truth_region[None, :]
                ).sum(axis=0)
                rows.append({
                    "method": args.method,
                    "T": T,
                    "training_seed": args.training_seed,
                    "epidemic_id": index,
                    "target": target,
                    "region": region,
                    "status": status,
                    "extinct": bool(test["extinct"][index]),
                    "capped": bool(test["capped"][index]),
                    "simulator_nonfinite": bool(test["nonfinite"][index]),
                    **case_metrics(truth_region, sample_region),
                })
        if index in selected_examples:
            L_quantiles = np.quantile(L_samples, [0.05, 0.50, 0.95], axis=0)
            I_quantiles = np.quantile(I_samples, [0.05, 0.50, 0.95], axis=0)
            np.savez_compressed(
                out_dir / "examples" / f"epidemic_{index:04d}.npz",
                epidemic_id=index,
                D=test["D"][index].numpy(),
                L_truth=test["L"][index].numpy(),
                I_truth=test["I"][index].numpy(),
                L_samples=L_samples,
                I_samples=I_samples,
                L_quantiles=L_quantiles,
                I_quantiles=I_quantiles,
            )
        if (index + 1) % max(1, test["D"].shape[0] // 10) == 0:
            print(f"evaluated {index + 1}/{test['D'].shape[0]} epidemics")

    per_case = pd.DataFrame(rows)
    per_case.to_csv(out_dir / "per_epidemic_metrics.csv", index=False)
    run_summary = aggregate_run(per_case, rank_store, n_post=args.n_post)
    run_summary.to_csv(out_dir / "per_run_summary.csv", index=False)
    np.savez_compressed(out_dir / "sbc_ranks.npz", **rank_store)

    n_timing = min(args.timing_datasets, test["D"].shape[0])
    timings = benchmark_inference(
        loaded,
        test["D"][:n_timing],
        n_post=args.n_post,
        n_ode_steps=args.n_ode_steps,
        sample_batch=sample_batch,
        repetitions=args.timing_repetitions,
    )
    timings.insert(0, "method", args.method)
    timings.insert(1, "T", T)
    timings.insert(2, "training_seed", args.training_seed)
    timings["n_datasets"] = n_timing
    timings["n_post"] = args.n_post
    timings["n_ode_steps"] = args.n_ode_steps if args.method == "cfm" else np.nan
    values = timings["seconds_per_dataset"].to_numpy(dtype=float)
    timings["mean_seconds_per_dataset"] = float(values.mean())
    timings["standard_error_seconds_per_dataset"] = (
        float(values.std(ddof=1) / math.sqrt(values.size))
        if values.size > 1 else np.nan
    )
    timings["median_seconds_per_dataset"] = float(np.median(values))
    timings["iqr_seconds_per_dataset"] = float(
        np.quantile(values, 0.75) - np.quantile(values, 0.25)
    )
    timings.to_csv(out_dir / "inference_timings.csv", index=False)

    if args.swiss and T == 308:
        evaluate_swiss(loaded, args, out_dir, sample_batch)

    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "T": T,
        "n_dyn": n_dyn,
        "sample_batch": sample_batch,
        "hardware": hardware_metadata(device),
    }
    (out_dir / "evaluation_config.json").write_text(json.dumps(config, indent=2))
    complete.write_text("complete\n")
    print(f"saved evaluation -> {out_dir}")
    return out_dir


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
