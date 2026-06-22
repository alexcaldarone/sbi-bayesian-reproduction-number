"""Initial scripted-R recovery experiment.

Edit the globals below, then run:

    PYTHONPATH=src python scripts/experiment_scripted_r_recovery.py
"""

from __future__ import annotations

import json
import torch

from _scripted_experiment_common import (
    evaluate_samples,
    make_run_dir,
    plot_coverage,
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
OBSERVATION = "poisson"  # "poisson" | "negbin"
GAMMA = None             # e.g. 10 or 2 for negbin
R_SCENARIO = "piecewise" # "piecewise" | "dieout" | "logistic_up_down"
LAM0_SEED = 120.0
SEED = 123
LSTM_HIDDEN = 128
GRU_HIDDEN = 128


def main() -> None:
    device = prepare_run(SEED, DEVICE)
    out_dir = make_run_dir(
        "results/scripted_r_recovery",
        suffix=f"{R_SCENARIO}-{OBSERVATION}",
    )
    print(f"Run dir: {out_dir}")
    print(f"Device: {device}")

    print("Simulating training data ...")
    L_train, I_train, D_train, R_obs = simulate_dataset(
        R_SCENARIO,
        N_TRAIN,
        LAM0_SEED,
        OBSERVATION,
        GAMMA,
        SEED,
        log_every=max(1, N_TRAIN // 5),
    )
    print("Simulating test data ...")
    L_test, I_test, D_test, _ = simulate_dataset(
        R_SCENARIO,
        N_TEST,
        LAM0_SEED,
        OBSERVATION,
        GAMMA,
        SEED + 1,
        log_every=max(1, N_TEST // 5),
    )

    print("Training AutoRegressiveLIFlow ...")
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

    print("Sampling posteriors ...")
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
    metrics["experiment"] = {
        "R_scenario": R_SCENARIO,
        "observation": OBSERVATION,
        "gamma": GAMMA,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "n_post_samples": N_POST_SAMPLES,
        "lam0_seed": LAM0_SEED,
        "seed": SEED,
        "R_obs": R_obs.tolist(),
        "checkpoint": str(ckpt),
    }

    write_outputs(out_dir, metrics, coverage)
    plot_examples(out_dir, L_test, I_test, D_test, L_samples, I_samples,
                  title_prefix=f"{R_SCENARIO} {OBSERVATION}")
    plot_coverage(out_dir, coverage, title="Scripted R recovery coverage")
    with (out_dir / "run_globals.json").open("w") as f:
        json.dump(metrics["experiment"], f, indent=2, default=str)

    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
