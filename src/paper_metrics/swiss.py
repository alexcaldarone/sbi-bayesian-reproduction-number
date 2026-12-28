"""Align Swiss quantiles once for both the paper figures and the agreement tables."""

import numpy as np
import pandas as pd

from .scores import ESTIMATORS, QUANTILES, WINDOWS, interval_overlap

SHORT_DATES = pd.date_range("2020-08-03", "2020-12-07")
LONG_DATES = pd.date_range("2020-08-03", "2021-07-03")


def days(dates, target):
    """Report R from the first observation and I over the entire latent period."""
    return dates[28:] if target == "R" else dates


def _check_dates(frame, expected):
    if not frame.index.equals(expected):
        raise ValueError(
            f"Expected {len(expected)} daily rows from {expected[0]} to {expected[-1]}"
        )


def _quantiles(frame):
    values = frame.to_numpy(dtype=float).T
    if not np.isfinite(values).all() or (np.diff(values, axis=0) < 0).any():
        raise ValueError("Non-finite or unordered interval")
    return values


def fixed_series(frame, *, require_reference=True, dates=SHORT_DATES):
    """Normalize daily quantiles for Table 6 and Figure 7, preserving method order."""
    methods = ESTIMATORS if require_reference else ESTIMATORS[:-1]
    if set(frame.method) != set(methods):
        raise ValueError("Unexpected methods for the fixed Swiss comparison")
    curves = {}
    for method in methods:
        curves[method] = {}
        for target in ("R", "I"):
            x = frame[(frame.method == method) & (frame.target == target)].set_index("date")
            _check_dates(x, dates)
            curves[method][target] = _quantiles(x.loc[days(dates, target), QUANTILES])
    return curves


def fresh_fixed(config, frame):
    n = config["simulator"]["observation_length"] + config["simulator"]["k_m"] - 1
    return fixed_series(
        frame, require_reference="mcmc" in frame.method.values, dates=SHORT_DATES[:n]
    )


def saved_fixed(inputs):
    neural = pd.read_csv(inputs / "swiss_neural.csv", parse_dates=["date"])
    mcmc = pd.read_csv(inputs / "swiss_mcmc.csv", parse_dates=["date"]).assign(method="mcmc")
    return fixed_series(pd.concat([neural, mcmc]))


def diagnostics(diag, *, n_days=len(SHORT_DATES)):
    """Flag non-deterministic coordinates and identify the final 14 latent days."""
    late = diag.variable.str.split("_").str[-1].astype(int) >= n_days - 14
    failed = ~diag.deterministic & ~(
        (diag.rhat < 1.01) & (diag.ess_bulk >= 400) & (diag.ess_tail >= 400)
    )
    return diag.assign(flagged=failed, final14=late)


def _long_neural(path):
    # Both original CSVs label latent day t with detection day t+1.
    # Require the old dates so a corrected series cannot be shifted twice.
    data = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    _check_dates(data, LONG_DATES + pd.Timedelta(days=1))
    data.index = LONG_DATES
    return data


def _neural_frame(inputs, method, approach, rolling_output):
    if rolling_output is None:
        return _long_neural(inputs / f"{approach}_{method}.csv")
    path = (
        inputs / f"swiss_direct_{method}.npz"
        if approach == "direct"
        else rolling_output / f"rolling_{method}.npz"
    )
    with np.load(path) as arrays:
        frame = pd.DataFrame(index=pd.to_datetime(arrays["dates"].astype(str)))
        _check_dates(frame, LONG_DATES)
        for key in ("R", "I"):
            for name, row in zip(QUANTILES, arrays[key], strict=True):
                frame[f"{key}_{name}"] = row
    return frame


def long_series(inputs, mcmc, rolling_output=None):
    """Table 7 and Figure 9 use neural 90% and sequential 95% intervals."""
    curves = {}
    for method in ("bayesflow", "cfm"):
        for approach in ("direct", "rolling"):
            x = _neural_frame(inputs, method, approach, rolling_output)
            curves[f"{approach}_{method}"] = {
                k: _quantiles(x.loc[days(LONG_DATES, k), [f"{k}_{q}" for q in QUANTILES]])
                for k in ("R", "I")
            }
    ref = pd.read_csv(mcmc, parse_dates=["Date"]).query("tau == 'tau=0.025'")
    curves["mcmc"] = {}
    for target in ("R", "I"):
        x = ref[ref.quantity == target].set_index("Date").sort_index()
        _check_dates(x, days(LONG_DATES, target))
        curves["mcmc"][target] = _quantiles(x[["ql", "median", "qu"]])
    return curves


def summarize(curves, *, long=False):
    """Daily median RMSE, interval intersection over union, widths and peak dates."""
    rows = []
    windows = {"all": slice(None)} if long else WINDOWS
    for method, targets in curves.items():
        if long and method == "mcmc":
            continue  # Table 7 only reports the 90% neural widths.
        for target, q in targets.items():
            dates = days(LONG_DATES if long else SHORT_DATES, target)[: q.shape[1]]
            for name, ix in windows.items():
                lo, mid, hi = q[:, ix]
                if not mid.size:  # The 12-day smoke run has no earlier R window.
                    continue
                row = dict(
                    method=method,
                    target=target,
                    period=name,
                    days=len(mid),
                    width90=(hi - lo).mean(),
                    peak_date=dates[ix][mid.argmax()].date(),
                    peak_median=mid.max(),
                )
                if "mcmc" in curves:
                    low, ref, high = curves["mcmc"][target][:, ix]
                    row["days_covering_reference"] = int(((lo <= ref) & (ref <= hi)).sum())
                    if method != "mcmc":
                        row["rmse"] = np.sqrt(np.mean((mid - ref) ** 2))
                        row["overlap"] = interval_overlap(lo, hi, low, high)
                rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(summary):
    """Reshape the full-period summaries into Tables 6 and 7."""
    full = summary[summary.period == "all"].set_index(["method", "target"])
    metrics = ["rmse", "overlap", "width90"]
    table = pd.concat(
        [full.xs(k, level="target")[metrics].add_prefix(k + "_") for k in ("R", "I")], axis=1
    )
    return table.rename_axis("estimator").reset_index()
