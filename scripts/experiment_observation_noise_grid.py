"""Initial Poisson / negative-binomial observation-noise grid.

Edit the globals below, then run:

    PYTHONPATH=src python scripts/experiment_observation_noise_grid.py
"""

from __future__ import annotations

import csv
import json
import torch

from _scripted_experiment_common import (
    evaluate_samples,
    make_run_dir,
    plot_examples,
    prepare_run,
    sample_posterior,
    simulate_dataset,
    train_model,
    write_outputs,
)


N_TRAIN = 10_000
N_TEST = 500
N_POST_SAMPLES = 200
N_EPOCHS = 20
BATCH = 12
LR = 1.0e-3
DEVICE = "cuda"
R_SCENARIO = "piecewise"
OBSERVATION_GRID = [
    ("poisson", None),
    ("negbin", 50),
    ("negbin", 10),
    ("negbin", 2),
]
LAM0_SEED = 120.0
SEED = 789
LSTM_HIDDEN = 128
GRU_HIDDEN = 128


def _label(observation: str, gamma: float | None) -> str:
    return observation if gamma is None else f"{observation}_gamma_{gamma:g}"


def _summary_row(label: str, observation: str, gamma: float | None, metrics: dict) -> dict:
    return {
        "setting": label,
        "observation": observation,
        "gamma": "" if gamma is None else gamma,
        "R_rmse": metrics["R"]["rmse"],
        "R_coverage_95": metrics["R"]["coverage_95"],
        "R_width_95": metrics["R"]["mean_width_95"],
        "log1p_I_rmse": metrics["log1p_I"]["rmse"],
        "log1p_I_coverage_95": metrics["log1p_I"]["coverage_95"],
        "log1p_I_width_95": metrics["log1p_I"]["mean_width_95"],
    }


def main() -> None:
    device = prepare_run(SEED, DEVICE)
    out_dir = make_run_dir("results/observation_noise_grid", suffix=R_SCENARIO)
    print(f"Run dir: {out_dir}")
    print(f"Device: {device}")

    all_metrics = {
        "experiment": {
            "R_scenario": R_SCENARIO,
            "observation_grid": OBSERVATION_GRID,
            "n_train": N_TRAIN,
            "n_test": N_TEST,
            "n_post_samples": N_POST_SAMPLES,
            "lam0_seed": LAM0_SEED,
            "seed": SEED,
        },
        "by_observation": {},
    }
    rows = []

    for idx, (observation, gamma) in enumerate(OBSERVATION_GRID):
        label = _label(observation, gamma)
        setting_dir = out_dir / label
        (setting_dir / "plots").mkdir(parents=True, exist_ok=True)
        (setting_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        print(f"Running observation setting: {label}")

        L_train, I_train, D_train, R_obs = simulate_dataset(
            R_SCENARIO,
            N_TRAIN,
            LAM0_SEED,
            observation,
            gamma,
            SEED + 10 * idx,
            log_every=max(1, N_TRAIN // 5),
        )
        L_test, I_test, D_test, _ = simulate_dataset(
            R_SCENARIO,
            N_TEST,
            LAM0_SEED,
            observation,
            gamma,
            SEED + 10 * idx + 1,
            log_every=max(1, N_TEST // 5),
        )

        model = train_model(
            L_train,
            I_train,
            D_train,
            device=device,
            n_epochs=N_EPOCHS,
            lr=LR,
            batch=BATCH,
            lstm_hidden=LSTM_HIDDEN,
            gru_hidden=GRU_HIDDEN,
        )
        ckpt = setting_dir / "checkpoints" / "ar_li_flow.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "ctor": {"lstm_hidden": LSTM_HIDDEN, "gru_hidden": GRU_HIDDEN},
            },
            ckpt,
        )

        L_samples, I_samples = sample_posterior(
            model,
            D_test,
            n_samples=N_POST_SAMPLES,
            device=device,
        )
        metrics, coverage = evaluate_samples(
            L_test,
            I_test,
            L_samples,
            I_samples,
            include_crossing_lag=(R_SCENARIO == "piecewise"),
        )
        metrics["R_obs"] = R_obs.tolist()
        metrics["checkpoint"] = str(ckpt)
        all_metrics["by_observation"][label] = metrics
        rows.append(_summary_row(label, observation, gamma, metrics))

        write_outputs(setting_dir, metrics, coverage)
        plot_examples(setting_dir, L_test, I_test, D_test, L_samples, I_samples,
                      title_prefix=label)

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    with (out_dir / "metrics_by_observation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(all_metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
