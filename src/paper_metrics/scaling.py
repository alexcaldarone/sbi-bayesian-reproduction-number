"""Common reductions for runtime and accuracy across observation horizons."""

import numpy as np
import pandas as pd

from .scores import rank_ks, score_days

TARGETS = ("L", "log1p_I")
METHODS = ("bayesflow", "cfm")


def timing_table(training, inference, horizons, seeds, benchmark):
    """Table 5. Average training over fits and inference over all timed repetitions."""
    times = []
    repeats = benchmark["repeats"]
    expected = sorted((s, r) for s in seeds for r in range(1, repeats + 1))
    for t in horizons:
        for method in METHODS:
            a = training[(training.method == method) & (training["T"] == t)]
            b = inference[(inference.method == method) & (inference["T"] == t)]
            if (
                sorted(a.seed) != sorted(seeds)
                or sorted(zip(b.seed, b.repetition)) != expected
                or not b.n_datasets.eq(benchmark["n_cases"]).all()
                or not b.n_post.eq(benchmark["posterior_draws"]).all()
                or a.trainable_parameters.nunique() != 1
                or not np.isfinite(a.training_seconds).all()
                or not np.isfinite(b.seconds_per_dataset).all()
            ):
                raise ValueError(f"Incomplete timing records for {method}, T={t}")
            times.append(
                [
                    t,
                    method,
                    a.trainable_parameters.iloc[0],
                    a.training_seconds.mean() / 3600,
                    b.seconds_per_dataset.mean(),
                ]
            )
    return pd.DataFrame(
        times, columns=["T", "method", "parameters", "training_hours", "inference_seconds"]
    )


def horizon_case(target, truth, draws):
    """Preserve the horizon study's strict ranks on the original reporting scale."""
    if target == "log1p_I":
        # The historical evaluation applied log1p in the input dtype. Casting
        # first breaks ties between nearby float32 draws and the truth.
        truth, draws = np.log1p(truth), np.log1p(draws)
    return score_days(truth, draws)


def horizon_fit(cases, histogram):
    """Summarize one fitted estimator before averaging across training seeds."""
    if cases.empty or not np.isfinite(cases[["mse", "crps", "coverage90"]]).all().all():
        raise ValueError("Nonfinite or missing horizon scores")
    return dict(
        rmse=np.sqrt(cases.mse.mean()),
        crps=cases.crps.mean(),
        coverage90=cases.coverage90.mean(),
        rank_ks=rank_ks(histogram, midpoint=False),
    )


def horizon_table(rows, output, *, smoke=False):
    """Table 9 and Figure 6 use sample standard deviations across training seeds."""
    per_seed = pd.DataFrame(
        rows, columns=["target", "T", "method", "seed", "rmse", "crps", "coverage90", "ks"]
    )
    if per_seed.duplicated(["target", "T", "method", "seed"]).any():
        raise ValueError("Duplicate horizon fit")
    per_seed.to_csv(output / "horizons_by_seed.csv", index=False)
    accuracy = per_seed.drop(columns="seed").groupby(["target", "T", "method"]).agg(["mean", "std"])
    accuracy.columns = ["_".join(pair) for pair in accuracy.columns]
    if smoke:
        accuracy = accuracy.fillna(0)  # Only one tiny fit per method in the smoke run.
    return accuracy.reset_index()
