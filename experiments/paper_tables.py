"""Recompute the manuscript estimates from scores, ranks and quantiles."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from paper_metrics import swiss
from paper_metrics.scaling import (
    METHODS,
    TARGETS,
    horizon_fit,
    horizon_table,
    timing_table,
)
from paper_metrics.scores import (
    ESTIMATORS,
    WINDOWS,
    central90,
    interval_summary,
    pool_scores,
    saved_cases,
)

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (100, 200, 308, 400, 500)
METRICS = ("rmse", "crps", "coverage90", "coverage95", "width90", "ks")


def settings():
    """Table 1 is a design table, not a set of fitted estimates."""

    def read(n):
        (path,) = (ROOT / "experiments").glob(f"{n:02d}_*/config.yaml")
        return yaml.safe_load(path.read_text())

    def budget(profile):
        return " / ".join(str(profile[k]) for k in ("chains", "burn_in", "retained_per_chain"))

    cfg = read(1)
    if any(read(n)["mcmc"] != cfg["mcmc"] for n in (2, 3)):
        raise ValueError("Simulation MCMC protocols differ")
    train = cfg["training"]
    model = cfg["simulator"]
    rows = [
        ("Simulations", cfg["training"]["n_simulations"]),
        ("BayesFlow days", model["observation_length"]),
        ("CFM training days", f"{train['cfm_minimum_length']} to {train['cfm_maximum_length']}"),
        ("Latent days", "T + K_m - 1"),
        ("Stationary AR(1) phi", model["phi"]),
        ("Innovation SD", model["sigma"]),
        ("Mean at latent index j", "0.15 exp(-0.5 ((j-(N-1)/2)/max(1,0.22N))^2)"),
        ("Initial Poisson mean", model["lam0"]),
        ("Renewal", model["observation"]),
        ("Delay lags", model["k_m"]),
        ("Delay", "G(5.3,3.2) + G(5.5,3.8), bins (k-0.5,k+0.5], normalized"),
        ("Infectivity lags", model["k_w"]),
        ("Infectivity", "G(4.8,2.3), first bin (0,1.5], then (k-0.5,k+0.5], normalized"),
        ("BayesFlow MAF transforms", cfg["bayesflow"]["num_transforms"]),
        ("Hidden features", cfg["bayesflow"]["hidden_features"]),
        ("Summary dimension", cfg["bayesflow"]["summary_dim"]),
        ("CFM Euler steps", cfg["evaluation"]["cfm_ode_steps"]),
        ("Shared baseline epidemics", cfg["evaluation"]["n_cases"]),
        ("Neural draws", cfg["evaluation"]["posterior_draws"]),
        ("Chains / warm-up / retained per chain", "No thinning"),
        ("Tables 2 to 4, Figures 4 and 5", budget(cfg["mcmc"])),
        ("Figure 3", budget(cfg["examples"])),
        ("Figure 7", budget(read(4)["mcmc"])),
        ("Figure 9 per rolling window", "1 / 1000 / 20000"),
        ("Figures 10 to 12", budget(read(9)["evaluation"]["mcmc"])),
    ]
    return pd.DataFrame(rows, columns=["component", "setting"])


def recovery(inputs, output, *, joint):
    """Tables 2 and 8. Pool case-day losses before taking the square root."""
    methods = ("bayesflow", "cfm") if joint else ESTIMATORS
    targets = ("phi", "sigma", *TARGETS) if joint else TARGETS
    draws = 1000 if joint else 2000
    n = 200 if joint else 25
    rows, boundary = [], []
    with np.load(inputs / ("joint_scores.npz" if joint else "baseline.npz")) as data:
        if joint:
            prior = {"phi": 0.895, "sigma": np.sqrt(0.03 * 0.25)}
            rmse = {k: np.sqrt(np.mean((data[k] - v) ** 2)) for k, v in prior.items()}
            retry = data["resample_attempts"]
            pd.DataFrame(
                [{**rmse, "retries": retry.sum(), "cases_retried": (retry > 0).sum()}]
            ).to_csv(output / "joint_prior_rmse.csv", index=False)
        else:
            ids = np.sort(np.random.default_rng(20261129).choice(200, 25, replace=False))
            np.testing.assert_array_equal(data["ids"], ids)
            diagnostics = pd.read_csv(inputs / "baseline_diagnostics.csv")
            if sorted(diagnostics.dataset) != [f"baseline_{i:03d}" for i in ids]:
                raise ValueError("Baseline diagnostics do not identify the frozen cases")
            diagnostics.to_csv(output / "baseline_diagnostics.csv", index=False)
        for method in methods:
            for target in targets:
                cases = saved_cases(data, method, target, n, 127 if target in TARGETS else 1)
                for label, days in WINDOWS.items():
                    if joint and label != "all":
                        continue
                    stats = pool_scores(cases, draws, window=days)
                    stats["ks"] = stats.pop("ks_distance")
                    row = dict(method=method, target=target, **stats)
                    if label == "all":
                        rows.append(row)
                    else:
                        period = "final14" if label == "last14" else label
                        boundary.append(dict(row, period=period))
    if not joint:
        pd.DataFrame(boundary, columns=["method", "target", "period", *METRICS]).to_csv(
            output / "baseline_boundary.csv", index=False
        )
    return pd.DataFrame(rows, columns=["method", "target", *METRICS])


def shifts(inputs, output):
    """Tables 3 and 4. All 25 datasets enter each denominator, even failed fits."""
    df = pd.read_csv(inputs / "shifts.csv.gz")
    diag = pd.read_csv(inputs / "shift_diagnostics.csv.gz")
    acceptance = pd.read_csv(inputs / "intervention_acceptance.csv")
    scenarios = [f"O{i}" for i in range(1, 9)]
    count_laws = ["poisson", "gamma_1000", "gamma_300", "gamma_100", "gamma_30", "gamma_10"]
    if len(df) != 350 * 3 * 2 or len(diag) != 350 or diag.dataset.nunique() != 350:
        raise ValueError("Incomplete simulation cohort")
    totals = diag.assign(fixed=diag.I_fixed.eq(4)).groupby("setting").fixed.sum()
    totals.rename("all_four_infection_paths_fixed").to_csv(output / "chain_movement.csv")
    if (totals[scenarios[:4]].sum(), totals[scenarios[4:]].sum()) != (30, 88):
        raise ValueError("Incorrect chain-movement totals")
    if (
        df.invalid_intervals.sum() != 4
        or df.query(
            "setting=='O8' and target=='log1p_I' and method=='bayesflow'"
        ).invalid_intervals.sum()
        != 4
    ):
        raise ValueError("Unexpected count of undefined infection intervals")
    if acceptance.set_index("setting").loc["O7", "L_accepted"] != 0:
        raise ValueError("Unexpected O7 acceptance count")
    result = []
    for group in (scenarios, count_laws):
        rows = []
        for setting in group:
            ids = {f"{setting}_{i:03d}" for i in range(25)}
            if set(diag[diag.setting == setting].dataset) != ids:
                raise ValueError(f"Missing diagnostics for {setting}")
            for method in ("bayesflow", "flow_matching", "mcmc"):
                row = [setting, method]
                for target in TARGETS:
                    x = df[(df.setting == setting) & (df.method == method) & (df.target == target)]
                    if set(x.dataset) != ids or len(x) != 25 or not x.days.eq(127).all():
                        raise ValueError(f"Incomplete or duplicated cases in {setting}")
                    # The four undefined O8 infection intervals counted as misses.
                    stats = interval_summary(x.sse.sum(), x.covered.sum(), x.days.sum())
                    row.extend([stats["rmse"], stats["coverage90"]])
                rows.append(row)
        result.append(
            pd.DataFrame(
                rows,
                columns=[
                    "setting",
                    "method",
                    "L_rmse",
                    "L_coverage90",
                    "log1p_I_rmse",
                    "log1p_I_coverage90",
                ],
            )
        )
    return result


def horizons(inputs, output):
    """Tables 5 and 9. Original timing passes and unfiltered full-cohort scores."""
    train = pd.read_csv(inputs / "training_scaling.csv")
    infer = pd.read_csv(inputs / "inference_timings.csv")
    cases = pd.read_csv(inputs / "horizons.csv.gz")
    benchmark = yaml.safe_load((ROOT / "experiments/06_runtime/config.yaml").read_text())[
        "evaluation"
    ]
    times = timing_table(
        train.rename(columns={"training_seed": "seed"}),
        infer.rename(columns={"training_seed": "seed"}),
        HORIZONS,
        range(3),
        benchmark,
    )
    scores = []
    with np.load(inputs / "horizon_ranks.npz") as hist:
        for t in HORIZONS:
            for method in METHODS:
                for seed in range(3):
                    for target in TARGETS:
                        c = cases[
                            (cases.method == method)
                            & (cases["T"] == t)
                            & (cases.training_seed == seed)
                            & (cases.target == target)
                        ]
                        h = hist[f"{method}_{t}_{seed}_{target}"]
                        if (
                            sorted(c.epidemic_id) != list(range(200))
                            or not c.nonfinite_rate.eq(0).all()
                            or len(h) != 1001
                            or h.sum() != 200 * (t + 27)
                        ):
                            raise ValueError("Invalid held-out cohort or ranks")
                        fit = horizon_fit(c, h)
                        scores.append(
                            [
                                target,
                                t,
                                method,
                                seed,
                                fit["rmse"],
                                fit["crps"],
                                fit["coverage90"],
                                fit["rank_ks"],
                            ]
                        )
    return times, horizon_table(scores, output)


def switzerland(inputs, output, curves, long):
    """Export the two Swiss comparisons and the additional manuscript diagnostics."""
    summary = swiss.summarize(curves)
    fixed = swiss.comparison_table(summary)
    boundary = summary[summary.period != "all"].rename(
        columns={"period": "window", "days_covering_reference": "median_contained"}
    )
    boundary["window"] = boundary.window.replace({"last14": "final14"})
    boundary[["method", "target", "window", "days", "median_contained", "width90"]].to_csv(
        output / "swiss_boundary.csv", index=False
    )
    peaks = summary[(summary.target == "I") & (summary.period == "all")]
    peaks[["method", "peak_date", "peak_median"]].rename(columns={"peak_date": "date"}).to_csv(
        output / "swiss_infection_peaks.csv", index=False
    )
    diag = swiss.diagnostics(pd.read_csv(inputs / "swiss_diagnostics.csv"))
    diag.to_csv(output / "swiss_diagnostics.csv", index=False)
    if (len(diag), diag.flagged.sum(), (diag.flagged & diag.final14).sum()) != (254, 45, 16):
        raise ValueError("Swiss diagnostics disagree with the reported fit")
    widths = []
    with np.load(inputs / "swiss_joint.npz") as samples:
        for method in ("bayesflow", "cfm"):
            for target in ("R", "I"):
                x = (
                    np.exp(samples[method + "_L"][:, 28:])
                    if target == "R"
                    else samples[method + "_I"]
                )
                lower, _, upper = central90(x)
                width = (upper - lower).mean()
                reference = fixed.set_index("estimator").at[method, target + "_width90"]
                widths.append((method, target, width, reference, width / reference))
    pd.DataFrame(
        widths, columns=["method", "target", "joint_width90", "fixed_width90", "ratio"]
    ).to_csv(output / "swiss_joint_widths.csv", index=False)
    return fixed, swiss.comparison_table(swiss.summarize(long, long=True))
