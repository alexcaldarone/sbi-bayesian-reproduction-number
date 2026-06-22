"""Initial nowcasting / right-truncation stress test.

Edit the globals below, then run:

    PYTHONPATH=src python scripts/experiment_nowcasting_right_truncation.py
"""

from __future__ import annotations

import csv
import json
import torch

from _scripted_experiment_common import (
    apply_reporting,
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
OBSERVATION = "negbin"
GAMMA = 10
R_SCENARIO = "logistic_up_down"
REPORTING_SCENARIOS = ["complete", "right_truncated_14", "partial_final_14"]
LAM0_SEED = 120.0
SEED = 456
LSTM_HIDDEN = 128
GRU_HIDDEN = 128


def _flatten_recent_metrics(scenario: str, metrics: dict) -> dict:
    row = {"reporting_scenario": scenario}
    for block_name in ("recent_R", "recent_log1p_I"):
        for key, value in metrics[block_name].items():
            row[f"{block_name}_{key}"] = value
    row["R_rmse"] = metrics["R"]["rmse"]
    row["R_coverage_95"] = metrics["R"]["coverage_95"]
    row["log1p_I_rmse"] = metrics["log1p_I"]["rmse"]
    row["log1p_I_coverage_95"] = metrics["log1p_I"]["coverage_95"]
    return row


def main() -> None:
    device = prepare_run(SEED, DEVICE)
    out_dir = make_run_dir(
        "results/nowcasting_right_truncation",
        suffix=f"{R_SCENARIO}-{OBSERVATION}",
    )
    print(f"Run dir: {out_dir}")
    print(f"Device: {device}")

    print("Simulating complete training data ...")
    L_train, I_train, D_train, R_obs = simulate_dataset(
        R_SCENARIO,
        N_TRAIN,
        LAM0_SEED,
        OBSERVATION,
        GAMMA,
        SEED,
        log_every=max(1, N_TRAIN // 5),
    )
    print("Simulating complete test data ...")
    L_test, I_test, D_test_complete, _ = simulate_dataset(
        R_SCENARIO,
        N_TEST,
        LAM0_SEED,
        OBSERVATION,
        GAMMA,
        SEED + 1,
        log_every=max(1, N_TEST // 5),
    )

    print("Training on complete detections ...")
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
    ckpt = out_dir / "checkpoints" / "ar_li_flow.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "ctor": {"lstm_hidden": LSTM_HIDDEN, "gru_hidden": GRU_HIDDEN},
        },
        ckpt,
    )

    all_metrics = {
        "experiment": {
            "R_scenario": R_SCENARIO,
            "observation": OBSERVATION,
            "gamma": GAMMA,
            "reporting_scenarios": REPORTING_SCENARIOS,
            "n_train": N_TRAIN,
            "n_test": N_TEST,
            "n_post_samples": N_POST_SAMPLES,
            "lam0_seed": LAM0_SEED,
            "seed": SEED,
            "R_obs": R_obs.tolist(),
            "checkpoint": str(ckpt),
        },
        "by_reporting_scenario": {},
    }
    rows = []

    for scenario in REPORTING_SCENARIOS:
        print(f"Evaluating reporting scenario: {scenario}")
        D_eval = apply_reporting(D_test_complete, scenario)
        L_samples, I_samples = sample_posterior(
            model,
            D_eval,
            n_samples=N_POST_SAMPLES,
            device=device,
        )
        metrics, coverage = evaluate_samples(L_test, I_test, L_samples, I_samples)
        all_metrics["by_reporting_scenario"][scenario] = metrics
        rows.append(_flatten_recent_metrics(scenario, metrics))
        scenario_dir = out_dir / scenario
        (scenario_dir / "plots").mkdir(parents=True, exist_ok=True)
        write_outputs(scenario_dir, metrics, coverage)
        plot_examples(scenario_dir, L_test, I_test, D_eval, L_samples, I_samples,
                      title_prefix=scenario)

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    with (out_dir / "recent_window_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(all_metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
