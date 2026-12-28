"""Matched neural evaluation and fixed-budget reference summaries for experiments 01–04."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from paper_metrics.scores import (
    WINDOWS,
    central90,
    interval_scores,
    pool_scores,
    score_days,
)

from ..posterior import load_posterior
from .paper_mcmc import case_ids, checked_batch, digest, fits, quantiles, settings
from .reference_contract import file_hashes


def baseline_checkpoints(here: Path, smoke: bool, *, transformer: bool) -> dict[str, Path]:
    root = here.parent / "01_paired_recovery" / (".smoke" if smoke else "outputs") / "checkpoints"
    paths = {"bayesflow_cnn_lstm": root / "bayesflow_cnn_lstm.pkl", "cfm": root / "cfm.pt"}
    if transformer:
        paths["bayesflow_transformer"] = root / "bayesflow_transformer.pkl"
    if not all(p.is_file() for p in paths.values()):
        raise FileNotFoundError(
            "first train the three checkpoints using experiment 01 in the same mode"
        )
    return paths


def sample(config, output, setting, simulator, observations, ids, checkpoints, *, smoke=False):
    """Retain the draws, case IDs, seeds and input/checkpoint fingerprints for later scoring."""
    evaluation = config["smoke" if smoke else "evaluation"]
    device = "cuda" if not smoke and torch.cuda.is_available() else "cpu"
    directory = output / "posteriors" / setting
    directory.mkdir(parents=True, exist_ok=True)
    offsets = {"bayesflow_cnn_lstm": 0, "cfm": 100000, "bayesflow_transformer": 200000}
    base = config["seeds"]["posterior"]
    if setting.startswith("O"):
        base += (int(setting[1:]) - 1) * 10000
    for method, checkpoint in checkpoints.items():
        posterior = load_posterior(
            checkpoint, expected_config=simulator, compatibility="strict", device=device
        )
        seeds = [base + offsets[method] + i for i in ids]
        latent, infections = [], []
        for seed, d in zip(seeds, observations, strict=True):
            torch.manual_seed(seed)
            post = posterior.sample(
                d, evaluation["posterior_draws"], n_steps=evaluation.get("cfm_ode_steps", 100)
            )
            latent.append(post.L[0])
            infections.append(post.I[0])
        np.savez_compressed(
            directory / f"{method}.npz",
            L=latent,
            I=infections,
            ids=ids,
            seeds=seeds,
            device=device,
            detections=digest(observations),
            checkpoint=file_hashes(checkpoint)["sha256"],
        )


def read_draws(output, setting, method, checkpoint, observations, ids, n_draws):
    path = output / "posteriors" / setting / f"{method}.npz"
    with np.load(path) as data:
        if (
            data["detections"] != digest(observations)
            or not np.array_equal(data["ids"], ids)
            or data["checkpoint"] != file_hashes(checkpoint)["sha256"]
            or data["L"].shape != data["I"].shape
            or data["L"].shape != (len(ids), n_draws, observations.shape[-1] + 27)
        ):
            raise ValueError(f"{path}: inputs or checkpoints changed, repeat evaluation")
        return {"L": data["L"].astype(float), "I": data["I"].astype(float)}


def evaluate(config, output, checkpoints, *, smoke):
    for setting in settings(config):
        batch = checked_batch(config, output, setting, smoke)
        sample(
            config,
            output,
            setting,
            batch.config,
            batch.D,
            case_ids(config, setting, smoke),
            checkpoints,
            smoke=smoke,
        )


def write_curves(directory, method, batch, draws):
    curves = {}
    for target, truth, x in (
        ("R", np.exp(batch.L), np.exp(draws["L"])),
        ("I", batch.I, draws["I"]),
    ):
        with np.errstate(invalid="ignore"):
            q = central90(x, axis=1)
        # Keep invalid endpoints visible as null. They count as misses in Tables 3–4.
        curves[target] = {
            "truth": truth.tolist(),
            **{
                key: np.where(np.isfinite(v), v, None).tolist()
                for key, v in zip(("lower", "median", "upper"), q)
            },
        }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{method}.json").write_text(
        json.dumps({"curves": curves}, allow_nan=False) + "\n"
    )


def summarize(config, output, checkpoints, *, smoke, filename):
    """Read all requested fits or fail. Never restrict a table to successful cases."""
    rows, by_case, diagnostics = [], [], []
    include_mcmc = (output / "mcmc").is_dir()
    n_draws = config["smoke" if smoke else "evaluation"]["posterior_draws"]
    for setting in settings(config):
        baseline = setting == "baseline"
        batch = checked_batch(config, output, setting, smoke)
        ids = case_ids(config, setting, smoke)
        for method in [*checkpoints, *(["mcmc"] if include_mcmc else [])]:
            paths, pooled, draws = [], [], {}
            count = n_draws
            neural = method != "mcmc"
            if neural:
                draws = read_draws(
                    output, setting, method, checkpoints[method], batch.D, ids, n_draws
                )
                directory = output / "evaluations"
                write_curves(directory if baseline else directory / setting, method, batch, draws)
            else:
                for job, d in zip(fits(config, setting, smoke), batch.D, strict=True):
                    meta = job.verify(output, d)
                    diagnostics.append(
                        {
                            k: meta[k]
                            for k in (
                                "dataset",
                                "diagnostics_passed",
                                "chains_no_L_change",
                                "chains_no_I_change",
                                "undefined_diagnostics",
                                "max_finite_rhat",
                                "min_finite_ess",
                                "run_seconds",
                            )
                        }
                    )
                    count = min(2000, job.chains * job.retained)
                    path = output / "mcmc" / job.name
                    paths.append(path)
                    pooled.append(quantiles(path, batch.config.n_dyn))

            for key, target, truth in (("L", "L", batch.L), ("I", "log1p_I", batch.I)):
                counts = key == "I"
                identity = {"setting": setting, "method": method, "target": target}
                if baseline:
                    scores = []
                    for i, y in enumerate(truth):
                        x = (
                            draws[key][i]
                            if neural
                            else np.loadtxt(
                                paths[i] / f"posterior_{key}.csv.gz", delimiter=",", skiprows=1
                            )
                        )
                        if x.shape != (count, batch.config.n_dyn):
                            raise ValueError("incorrect number or length of posterior draws")
                        scores.append(
                            score_days(y, x, None if neural else pooled[i][target], discrete=counts)
                        )
                    for period, window in WINDOWS.items():
                        rows.append(
                            {
                                **identity,
                                "period": period,
                                **pool_scores(scores, count, window=window),
                                "ties": sum(int(row["ties"][window].sum()) for row in scores),
                            }
                        )
                    continue

                y = np.log1p(truth.astype(float)) if counts else truth.astype(float)
                if neural:
                    values = np.log1p(draws[key]) if counts else draws[key]
                    with np.errstate(invalid="ignore"):
                        q = central90(values, axis=1)
                    invalid = int((~np.isfinite(values)).sum())
                else:
                    q = np.stack([d[target][1:4] for d in pooled], axis=1)
                    invalid = 0
                rows.append(
                    {
                        **identity,
                        **interval_scores(y, q, discrete=counts),
                        "nonfinite_draws": invalid,
                    }
                )
                for i, case in enumerate(ids):
                    by_case.append(
                        {
                            **identity,
                            "case": case,
                            **interval_scores(y[i], q[:, i], discrete=counts),
                        }
                    )
    result = pd.DataFrame(rows)
    result.to_csv(output / filename, index=False)
    result.to_csv(output / "summary.csv", index=False)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(output / "diagnostics.csv", index=False)
    if by_case:
        pd.DataFrame(by_case).to_csv(output / "by_case.csv", index=False)
