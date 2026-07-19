"""Build date-aligned figures and tables for the paper's results section.

The script consumes existing result directories and frozen checkpoints; it does
not retrain models. Older BayesFlow runs did not save real-data infection draws,
so those are sampled once and cached. One representative trajectory per existing
intervention scenario is regenerated with the experiment seed and evaluated with
the frozen intervention posterior.

Outputs
-------
figures/swiss_R_posterior_comparison.pdf
figures/swiss_I_posterior_comparison.pdf
    Date-aligned BayesFlow, direct conditional flow-matching,
    all-conditional flow-matching, and mean MCMC posterior summaries on Swiss
    detections, separated by target.
figures/bayesflow_simulated_recovery.pdf
    Four held-out BayesFlow reproduction-number trajectories.
figures/flow_matching_simulated_recovery.pdf
    Four held-out direct conditional flow-matching trajectories.
figures/inferred_sigma_extension.pdf
    Fixed-sigma versus inferred-sigma Swiss posteriors and sigma posterior.
figures/inferred_phi_extension.pdf
    Fixed-parameter versus inferred-phi Swiss posteriors and phi posterior.
figures/inferred_phi_sigma_extension.pdf
    Fixed-parameter versus jointly inferred-phi-and-sigma Swiss posteriors.
figures/intervention_design.pdf
    Mean reproduction-number curves used by the OU intervention scenarios.
figures/intervention_performance.pdf
    Existing intervention recovery metrics across scenarios.
figures/interventions/intervention_O*.pdf
    Intervention mean, truth, and either BayesFlow or direct flow-matching
    posterior for one regenerated trajectory per scenario.
figures/europe/countries/*.pdf
    Square country-level reproduction-number and infection summaries.
figures/europe/europe_R_overview_page_*.pdf
    Full-page reproduction-number small multiples for the European appendix.
tables/*.csv and tables/*.tex
    Simulated, Swiss, inferred-sigma, and intervention summaries.

The MCMC curve is the pointwise mean of the ``center``, ``lower``, and ``upper``
columns after selecting rows whose ``method`` is exactly ``MCMC``. This is an
average posterior summary across replicates, not a posterior pooled from draws.
The MCMC export and every neural posterior band use the same 5th, 50th, and
95th percentiles (a central 90% posterior interval).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import shutil
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from scripts._common import REPO_ROOT, seed_all  # noqa: E402
from scripts.experiment_scripted_intervention import (  # noqa: E402
    SCENARIOS,
    generate_scenario_data,
)
from scripts.train_sbi_ou import real_ch_observation  # noqa: E402
from scripts.train_flow_matching_ou_li import simulate_variable_li_set  # noqa: E402
from sbi_bayesianreproductionnumber.evaluation.metrics import crps_per_day  # noqa: E402
from sbi_bayesianreproductionnumber.evaluation.publication import (  # noqa: E402
    BAYESFLOW_COLOR,
    CFM_COLOR,
    DOUBLE_COLUMN_FIGSIZE,
    MCMC_COLOR,
    NEUTRAL_COLOR,
    PHI_COLOR,
    PHI_SIGMA_COLOR,
    SIGMA_COLOR,
    SIMFORMER_COLOR,
    SQUARE_FIGSIZE,
    TRANSFORMER_COLOR,
    TRUTH_COLOR,
    apply_publication_style,
    format_date_axis,
    save_pdf,
)
from sbi_bayesianreproductionnumber.models.sbi import LIFlowMatchingPosterior  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.constants import K_m, K_w, N_DYN, T  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.scripted import (  # noqa: E402
    apply_reporting_scenario,
    make_intervention_mean_curve,
)


OBSERVED_START = date(2020, 8, 31)
LATENT_START = OBSERVED_START - timedelta(days=K_m - 1)
POSTERIOR_COVERAGE = 0.90
POSTERIOR_LOWER_Q = 0.05
POSTERIOR_CENTER_Q = 0.50
POSTERIOR_UPPER_Q = 0.95
POSTERIOR_QUANTILES = (
    POSTERIOR_LOWER_Q,
    POSTERIOR_CENTER_Q,
    POSTERIOR_UPPER_Q,
)
COLORS = {
    "bayesflow": BAYESFLOW_COLOR,
    "bayesflow_transformer": TRANSFORMER_COLOR,
    "flow_matching": CFM_COLOR,
    "simformer": SIMFORMER_COLOR,
    "mcmc": MCMC_COLOR,
    "reference": TRUTH_COLOR,
    "sigma": SIGMA_COLOR,
    "phi": PHI_COLOR,
    "phi_sigma": PHI_SIGMA_COLOR,
    "fixed": BAYESFLOW_COLOR,
}


@dataclass
class PosteriorSamples:
    label: str
    L: np.ndarray
    I: np.ndarray
    phi: np.ndarray | None = None
    sigma: np.ndarray | None = None

    @property
    def R(self) -> np.ndarray:
        return np.exp(self.L)


class CPUUnpickler(pickle.Unpickler):
    """Load CUDA-created torch objects on CPU inside an ordinary pickle."""

    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _setup_style() -> None:
    apply_publication_style()


def _save_figure(
    fig: plt.Figure,
    stem: Path,
    *,
    preserve_page_size: bool = False,
) -> None:
    save_pdf(fig, stem, preserve_page_size=preserve_page_size)


def _format_dates(ax: plt.Axes) -> None:
    format_date_axis(ax, min_ticks=4, max_ticks=7)


def _day_columns(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in frame.columns if c.startswith("day_")]
    return sorted(cols, key=lambda c: int(c.split("_")[1]))


def _load_run_samples(run: Path, label: str) -> PosteriorSamples:
    npz_path = run / "posterior_real_D.npz"
    if npz_path.exists():
        data = np.load(npz_path)
        L = np.asarray(data["samples_L"], dtype=float)
        I = np.asarray(data["samples_I"], dtype=float)
        return PosteriorSamples(label=label, L=L, I=I)

    l_csv = run / "posterior_samples_real_D_L.csv"
    i_csv = run / "posterior_samples_real_D_I.csv"
    if not (l_csv.exists() and i_csv.exists()):
        raise FileNotFoundError(
            f"{run} does not contain both saved L and I real-data samples"
        )
    l_frame = pd.read_csv(l_csv)
    i_frame = pd.read_csv(i_csv)
    return PosteriorSamples(
        label=label,
        L=l_frame[_day_columns(l_frame)].to_numpy(dtype=float),
        I=i_frame[_day_columns(i_frame)].to_numpy(dtype=float),
    )


def _load_flow_matching_model(run: Path) -> LIFlowMatchingPosterior:
    checkpoint = run / "checkpoints" / "flow_matching_li.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = LIFlowMatchingPosterior(**blob.get("ctor", {}))
    model.load_state_dict(blob["state_dict"])
    return model.to("cpu").eval()


def _repair_legacy_embedding(posterior: Any) -> None:
    """Add attributes introduced after older transformer posteriors were pickled."""
    estimator = getattr(posterior, "posterior_estimator", None)
    if estimator is None:
        return
    for module in estimator.modules():
        name = module.__class__.__name__
        if name == "TransformerEpidemicEmbeddingPerStep":
            if not hasattr(module, "use_latent_self_attention"):
                module.use_latent_self_attention = False
            # These dimensions became explicit attributes after the July 13
            # checkpoint was trained. Infer them from its learned positional
            # embeddings so the frozen checkpoint remains reproducible.
            if not hasattr(module, "observation_length"):
                module.observation_length = int(module.d_pos_embedding.num_embeddings)
            if not hasattr(module, "n_dyn"):
                module.n_dyn = int(module.latent_pos_embedding.num_embeddings)
            if not hasattr(module, "k_m"):
                module.k_m = module.n_dyn - module.observation_length + 1
        if name == "TransformerEpidemicEmbedding":
            if not hasattr(module, "num_summary_tokens"):
                module.num_summary_tokens = 1
            if not hasattr(module, "use_latent_self_attention"):
                module.use_latent_self_attention = False


def _sample_bayesflow_real(
    run: Path,
    label: str,
    n_samples: int,
    cache_path: Path,
) -> PosteriorSamples:
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached["L"].shape[0] >= n_samples:
            phi = cached["phi"][:n_samples] if "phi" in cached.files else None
            sigma = cached["sigma"][:n_samples] if "sigma" in cached.files else None
            return PosteriorSamples(
                label=label,
                L=cached["L"][:n_samples],
                I=cached["I"][:n_samples],
                phi=phi,
                sigma=sigma,
            )

    checkpoint = run / "checkpoints" / "posterior.pkl"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    with checkpoint.open("rb") as handle:
        posterior = CPUUnpickler(handle).load()
    _repair_legacy_embedding(posterior)
    posterior.posterior_estimator.to("cpu").eval()

    holder: dict[str, float] = {}
    D_real, _ = real_ch_observation(holder)
    with torch.no_grad():
        draws = posterior.sample(
            (n_samples,), x=D_real.cpu(), show_progress_bars=False
        ).cpu().numpy()
    if draws.shape[1] < 2 * N_DYN:
        raise ValueError(
            f"posterior target has width {draws.shape[1]}, expected at least {2 * N_DYN}"
        )
    L = draws[:, :N_DYN]
    I = np.expm1(draws[:, N_DYN:2 * N_DYN]).clip(min=0.0)
    config_path = run / "config.json"
    config = _read_json(config_path) if config_path.exists() else {}
    infer_phi = bool(config.get("infer_phi", False))
    infer_sigma = bool(
        config.get("infer_sigma", draws.shape[1] > 2 * N_DYN and not infer_phi)
    )
    scalar_idx = 2 * N_DYN
    phi = draws[:, scalar_idx] if infer_phi else None
    scalar_idx += int(infer_phi)
    sigma = np.exp(draws[:, scalar_idx]) if infer_sigma else None

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"L": L, "I": I}
    if phi is not None:
        payload["phi"] = phi
    if sigma is not None:
        payload["sigma"] = sigma
    np.savez_compressed(cache_path, **payload)
    return PosteriorSamples(label=label, L=L, I=I, phi=phi, sigma=sigma)


def _latent_dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range(LATENT_START, periods=n, freq="D")


def _europe_dates(run: Path, n: int) -> pd.DatetimeIndex:
    config = _read_json(run / "config.json")
    observed_start = pd.Timestamp(config.get("window_start", OBSERVED_START))
    latent_start = observed_start - pd.Timedelta(days=K_m - 1)
    return pd.date_range(latent_start, periods=n, freq="D")


def _load_europe_summaries(run: Path) -> dict[str, pd.DataFrame]:
    posterior_dir = run / "posterior"
    if not posterior_dir.exists():
        raise FileNotFoundError(posterior_dir)
    required = {
        "R_q05", "R_q50", "R_q95",
        "I_q05", "I_q50", "I_q95",
    }
    summaries: dict[str, pd.DataFrame] = {}
    for path in sorted(posterior_dir.glob("*.csv")):
        frame = pd.read_csv(path)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing posterior columns {sorted(missing)}")
        summaries[path.stem] = frame
    if not summaries:
        raise ValueError(f"no European posterior summaries found in {posterior_dir}")
    return summaries


def _europe_band_level(frame: pd.DataFrame, legacy_level: float) -> float:
    if "lower_quantile" not in frame:
        return legacy_level
    lower = float(frame["lower_quantile"].iloc[0])
    upper = float(frame["upper_quantile"].iloc[0])
    return upper - lower


def plot_europe_country(
    country: str,
    frame: pd.DataFrame,
    dates: pd.DatetimeIndex,
    legacy_band_level: float,
    out: Path,
) -> None:
    """Create a square, two-panel country figure suitable for a LaTeX subfigure."""
    fig, axes = plt.subplots(2, 1, figsize=SQUARE_FIGSIZE, sharex=True)
    level = _europe_band_level(frame, legacy_band_level)
    for ax, target, ylabel in (
        (axes[0], "R", r"$R_{e,t}$"),
        (axes[1], "I", "infections"),
    ):
        lower = frame[f"{target}_q05"].to_numpy(dtype=float)
        median = frame[f"{target}_q50"].to_numpy(dtype=float)
        upper = frame[f"{target}_q95"].to_numpy(dtype=float)
        ax.fill_between(
            dates, lower, upper, color=COLORS["bayesflow"], alpha=0.18,
            linewidth=0, label=f"{level:.0%} posterior interval",
        )
        ax.plot(
            dates, median, color=COLORS["bayesflow"], lw=1.6,
            label="posterior median",
        )
        ax.set_ylabel(ylabel)
        _format_dates(ax)
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("date")
    fig.suptitle(country)
    fig.tight_layout()
    _save_figure(fig, out, preserve_page_size=True)


def plot_europe_overview_pages(
    summaries: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    legacy_band_level: float,
    output_dir: Path,
    *,
    countries_per_page: int = 10,
) -> list[Path]:
    """Create balanced full-page small multiples for the European appendix."""
    countries = sorted(summaries)
    outputs: list[Path] = []
    for page_idx, start in enumerate(range(0, len(countries), countries_per_page), 1):
        page_countries = countries[start:start + countries_per_page]
        ncols = 2
        nrows = math.ceil(len(page_countries) / ncols)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(7.2, 1.72 * nrows),
            sharex=True, sharey=True, squeeze=False,
        )
        for index, (ax, country) in enumerate(zip(axes.flat, page_countries)):
            frame = summaries[country]
            level = _europe_band_level(frame, legacy_band_level)
            ax.fill_between(
                dates,
                frame["R_q05"].to_numpy(dtype=float),
                frame["R_q95"].to_numpy(dtype=float),
                color=COLORS["bayesflow"], alpha=0.18, linewidth=0,
                label=f"{level:.0%} posterior interval",
            )
            ax.plot(
                dates, frame["R_q50"].to_numpy(dtype=float),
                color=COLORS["bayesflow"], lw=1.35,
                label="posterior median",
            )
            ax.set_title(country, loc="left")
            if index % ncols == 0:
                ax.set_ylabel(r"$R_{e,t}$")
            _format_dates(ax)
        for ax in axes.flat[len(page_countries):]:
            ax.axis("off")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2)
        fig.subplots_adjust(bottom=0.075, hspace=0.34, wspace=0.18)
        stem = output_dir / f"europe_R_overview_page_{page_idx}"
        _save_figure(fig, stem)
        outputs.append(stem.with_suffix(".pdf"))
    return outputs


def build_europe_figures(
    run: Path,
    output_dir: Path,
    legacy_band_level: float,
) -> None:
    summaries = _load_europe_summaries(run)
    first = next(iter(summaries.values()))
    dates = _europe_dates(run, len(first))
    country_dir = output_dir / "countries"
    for country, frame in summaries.items():
        if len(frame) != len(dates):
            raise ValueError(
                f"{country} has {len(frame)} days; expected {len(dates)}"
            )
        plot_europe_country(
            country, frame, dates, legacy_band_level,
            country_dir / country.replace(" ", "_"),
        )
    plot_europe_overview_pages(
        summaries, dates, legacy_band_level, output_dir,
    )


def _reference_medians(path: Path) -> tuple[pd.Series, pd.Series]:
    """Use the repository's established head-alignment convention for RI_true."""
    obj = _read_json(path)
    R = np.asarray(obj["R.true"], dtype=float)
    I_full = np.asarray(obj["I.true"], dtype=float)
    I = I_full[K_w:] if len(I_full) >= len(R) + K_w else I_full
    r_dates = _latent_dates(len(R))
    i_dates = _latent_dates(len(I))
    return pd.Series(R, index=r_dates), pd.Series(I, index=i_dates)


def _quantiles(
    samples: np.ndarray,
    probs: tuple[float, ...] = POSTERIOR_QUANTILES,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Posterior quantiles under the shared neural/MCMC interval contract."""
    return np.quantile(samples, probs, axis=axis)


def _validate_mcmc_quantile_contract(frame: pd.DataFrame) -> None:
    """Fail if an MCMC summary is compared with a different interval level."""
    expected = {
        "lower_quantile": POSTERIOR_LOWER_Q,
        "center_quantile": POSTERIOR_CENTER_Q,
        "upper_quantile": POSTERIOR_UPPER_Q,
    }
    for column, value in expected.items():
        if column not in frame:
            raise ValueError(f"MCMC summary is missing quantile metadata {column!r}")
        observed = frame[column].dropna().unique()
        if len(observed) != 1 or not np.isclose(float(observed[0]), value):
            raise ValueError(
                f"MCMC {column}={observed.tolist()} does not match the neural "
                f"posterior quantile {value}"
            )


def _plot_band(
    ax: plt.Axes,
    dates: pd.DatetimeIndex,
    samples: np.ndarray,
    *,
    label: str,
    color: str,
    alpha: float = 0.18,
    linestyle: str = "-",
) -> None:
    q05, q50, q95 = _quantiles(samples)
    ax.fill_between(dates, q05, q95, color=color, alpha=alpha, linewidth=0)
    ax.plot(dates, q50, color=color, lw=1.7, ls=linestyle, label=label)


def _mean_mcmc_quantiles(path: Path, target: str) -> pd.DataFrame:
    """Average MCMC 5/50/95 summaries, never rows from other methods.

    The quantile levels are those used by ``f.MCMC.seq`` in the bundled MCMC
    implementation (``q_low=0.05`` and ``q_up=0.95``). The CSV stores only the
    values, so attach the known export contract explicitly for downstream checks.
    """
    frame = pd.read_csv(path)
    selected = frame[frame["method"].eq("MCMC")].copy()
    if selected.empty:
        raise ValueError(f"no rows with method='MCMC' in {path}")
    selected["date"] = pd.to_datetime(selected["date"])
    averaged = (
        selected.groupby("date", as_index=False)[["center", "lower", "upper"]]
        .mean()
        .sort_values("date")
    )
    averaged["target"] = target
    averaged["n_mcmc_replicates"] = int(selected["isim"].nunique())
    averaged["lower_quantile"] = POSTERIOR_LOWER_Q
    averaged["center_quantile"] = POSTERIOR_CENTER_Q
    averaged["upper_quantile"] = POSTERIOR_UPPER_Q
    _validate_mcmc_quantile_contract(averaged)
    return averaged


def _common_target_data(
    bayesflow_samples: np.ndarray,
    simformer_samples: np.ndarray,
    mcmc: pd.DataFrame,
    reference: pd.Series,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, pd.DataFrame, pd.Series]:
    """Crop every curve to exactly the same target-specific calendar dates."""
    b_dates = _latent_dates(bayesflow_samples.shape[1])
    s_dates = _latent_dates(simformer_samples.shape[1])
    m_dates = pd.DatetimeIndex(mcmc["date"])
    common = b_dates.intersection(s_dates).intersection(m_dates).intersection(reference.index)
    if common.empty:
        raise ValueError("BayesFlow, Simformer, MCMC, and reference have no common dates")
    b = bayesflow_samples[:, b_dates.get_indexer(common)]
    s = simformer_samples[:, s_dates.get_indexer(common)]
    m = mcmc.set_index("date").reindex(common)
    m.index.name = "date"
    m = m.reset_index()
    ref = reference.loc[common]
    return common, b, s, m, ref


def plot_swiss_methods_against_mcmc(
    target: str,
    methods: list[tuple[str, np.ndarray, str]],
    mcmc: pd.DataFrame,
    out: Path,
    *,
    title_suffix: str,
    low_band_opacity: bool = False,
) -> None:
    # Titles belong in the manuscript caption; keeping the panel uncluttered is
    # especially important when two square panels are placed side by side.
    del title_suffix
    _validate_mcmc_quantile_contract(mcmc)
    dates = pd.DatetimeIndex(mcmc["date"])
    for _, samples, _ in methods:
        dates = dates.intersection(_latent_dates(samples.shape[1]))
    if dates.empty:
        raise ValueError("neural posterior and MCMC summary have no common dates")

    aligned: list[tuple[str, np.ndarray, str]] = []
    for label, samples, color in methods:
        sample_dates = _latent_dates(samples.shape[1])
        aligned.append((label, samples[:, sample_dates.get_indexer(dates)], color))
    m = mcmc.set_index("date").reindex(dates)

    fig, ax = plt.subplots(figsize=SQUARE_FIGSIZE)
    method_alpha = 0.075 if low_band_opacity else 0.18
    mcmc_alpha = 0.09 if low_band_opacity else 0.16
    for label, samples, color in aligned:
        q05, q50, q95 = _quantiles(samples)
        ax.fill_between(
            dates, q05, q95, color=color, alpha=method_alpha, linewidth=0,
        )
        ax.plot(dates, q50, color=color, lw=1.8, label=f"{label} median")
    ax.fill_between(
        dates, m["lower"], m["upper"], color=COLORS["mcmc"],
        alpha=mcmc_alpha, linewidth=0,
    )
    n_rep = int(m["n_mcmc_replicates"].iloc[0])
    ax.plot(
        dates, m["center"], color=COLORS["mcmc"], lw=2.2,
        label=f"MCMC median (mean of {n_rep} runs)", zorder=5,
    )
    ax.set_ylabel(r"$R_{e,t}$" if target == "R" else "infections")
    ax.set_xlabel("date")
    ax.legend(ncol=1, loc="upper left")
    _format_dates(ax)
    ax.set_box_aspect(1)
    fig.tight_layout()
    _save_figure(fig, out, preserve_page_size=True)


def plot_bayesflow_simulated(run: Path, indices: list[int], out: Path) -> None:
    raw = np.load(run / "posterior_test_raw.npz")
    samples = np.asarray(raw["samples_R"], dtype=float)
    truth = np.exp(np.asarray(raw["L_test"], dtype=float))
    dates = _latent_dates(samples.shape[2])
    indices = [i for i in indices if 0 <= i < samples.shape[0]]
    if not indices:
        raise ValueError("no valid simulated trajectory indices")
    ncols = 2
    nrows = math.ceil(len(indices) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(DOUBLE_COLUMN_FIGSIZE[0], 2.2 * nrows),
        squeeze=False,
    )
    for ax, idx in zip(axes.flat, indices):
        _plot_band(ax, dates, samples[idx], label="BayesFlow 90% posterior",
                   color=COLORS["bayesflow"], alpha=0.22)
        ax.plot(dates, truth[idx], color=COLORS["reference"], lw=1.4, label="true trajectory")
        ax.set_ylabel(r"$R_{e,t}$")
        _format_dates(ax)
    for ax in axes.flat[len(indices):]:
        ax.axis("off")
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("BayesFlow posterior recovery on held-out simulated epidemics")
    fig.tight_layout()
    _save_figure(fig, out)


def _flow_matching_simulated_samples(
    model: LIFlowMatchingPosterior,
    run: Path,
    n_cases: int,
    n_post: int,
    n_steps: int,
    seed: int,
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cache_path.exists():
        cached = np.load(cache_path)
        if (
            cached["samples_L"].shape[0] >= n_cases
            and cached["samples_L"].shape[1] >= n_post
        ):
            return (
                cached["truth_L"][:n_cases],
                cached["truth_I"][:n_cases],
                cached["samples_L"][:n_cases, :n_post],
                cached["samples_I"][:n_cases, :n_post],
            )

    cfg = _read_json(run / "config.json")
    trajectories = simulate_variable_li_set(
        n_cases,
        min_T=T,
        max_T=T,
        lam0=float(cfg.get("lam0", 300.0)),
        phi=float(cfg["phi"]),
        sigma=float(cfg["sigma"]),
        mean_kind=cfg.get("mean_kind", "flat"),
        observation=cfg.get("observation", "poisson"),
        gamma=cfg.get("gamma"),
        seed=seed,
    )
    truth_L, truth_I, samples_L, samples_I = [], [], [], []
    with torch.no_grad():
        for trajectory in trajectories:
            L_s, I_s = model.sample(
                trajectory.D,
                n_post,
                n_steps=n_steps,
                max_batch=128,
            )
            truth_L.append(trajectory.L.numpy())
            truth_I.append(trajectory.I.numpy())
            samples_L.append(L_s.cpu().numpy())
            samples_I.append(I_s.cpu().numpy())
    arrays = (
        np.stack(truth_L), np.stack(truth_I),
        np.stack(samples_L), np.stack(samples_I),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        truth_L=arrays[0], truth_I=arrays[1],
        samples_L=arrays[2], samples_I=arrays[3],
    )
    return arrays


def plot_flow_matching_simulated(
    truth_L: np.ndarray,
    samples_L: np.ndarray,
    out: Path,
) -> None:
    dates = _latent_dates(truth_L.shape[1])
    n_cases = truth_L.shape[0]
    ncols = 2
    nrows = math.ceil(n_cases / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(DOUBLE_COLUMN_FIGSIZE[0], 2.2 * nrows),
        squeeze=False,
    )
    for idx, ax in enumerate(axes.flat[:n_cases]):
        _plot_band(
            ax,
            dates,
            np.exp(samples_L[idx]),
            label="Direct flow matching 90% posterior",
            color=COLORS["flow_matching"],
            alpha=0.22,
        )
        ax.plot(
            dates, np.exp(truth_L[idx]), color=COLORS["reference"],
            lw=1.4, label="true trajectory",
        )
        ax.set_ylabel(r"$R_{e,t}$")
        _format_dates(ax)
    for ax in axes.flat[n_cases:]:
        ax.axis("off")
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("Direct conditional flow-matching posterior recovery")
    fig.tight_layout()
    _save_figure(fig, out)


def _trajectory_metrics(truth: np.ndarray, samples: np.ndarray) -> dict[str, float]:
    median = np.median(samples, axis=1)
    q05, _, q95 = _quantiles(samples, axis=1)
    q025, q975 = np.quantile(samples, [0.025, 0.975], axis=1)
    return {
        "rmse_median": float(np.sqrt(np.mean((median - truth) ** 2))),
        "crps": float(crps_per_day(truth, samples).mean()),
        "width90": float(np.mean(q95 - q05)),
        "width95": float(np.mean(q975 - q025)),
        "coverage90": float(np.mean((truth >= q05) & (truth <= q95))),
        "coverage95": float(np.mean((truth >= q025) & (truth <= q975))),
    }


def _common_sbc_fields(run: Path) -> dict[str, Any]:
    metrics_path = run / "sbc_ou_li_metrics.json"
    if not metrics_path.exists():
        metrics_path = run / "flow_matching_metrics.json"
    metrics = _read_json(metrics_path)
    config_path = run / "config.json"
    # Some completed cluster runs were copied back without config.json.  Their
    # SBC metrics retain the simulator dimensions and hyperparameters needed by
    # this table, so use that metadata as the fallback rather than rejecting an
    # otherwise complete checkpoint/evaluation.
    config = _read_json(config_path) if config_path.exists() else metrics
    L = metrics.get("L", {})
    I = metrics.get("I", {})
    l_cov = L.get("mean_coverage_per_level", L.get("coverage", {}))
    i_cov = I.get("mean_coverage_per_level", I.get("coverage", {}))
    return {
        "n_train": config.get("n_sims"),
        "n_test": metrics.get("n_test", config.get("n_test")),
        "n_post": metrics.get("n_post_samples", config.get("n_post_samples")),
        "T_min": config.get("min_T", config.get("T", T)),
        "T_max": config.get("max_T", config.get("T", T)),
        "mean_kind": config.get("mean_kind"),
        "phi": config.get("phi"),
        "sigma_fixed": config.get("sigma"),
        "L_ks": L.get("ks_statistic_ranks_vs_uniform"),
        "L_cov90": l_cov.get("0.90"),
        "L_cov95": l_cov.get("0.95"),
        "I_ks": I.get("ks_statistic_ranks_vs_uniform"),
        "I_cov90": i_cov.get("0.90"),
        "I_cov95": i_cov.get("0.95"),
    }


def build_simulated_table(
    bayesflow_run: Path,
    bayesflow_transformer_run: Path,
    flow_matching_run: Path,
    simformer_train_run: Path,
    sigma_run: Path,
    phi_run: Path,
    phi_sigma_run: Path,
) -> pd.DataFrame:
    rows = []
    for label, run in (
        ("BayesFlow CNN-LSTM + MAF", bayesflow_run),
        ("BayesFlow transformer + MAF", bayesflow_transformer_run),
        ("Direct conditional flow matching", flow_matching_run),
        ("All-conditional flow matching", simformer_train_run),
        ("BayesFlow + inferred sigma", sigma_run),
        ("BayesFlow + inferred phi", phi_run),
        ("BayesFlow + inferred phi and sigma", phi_sigma_run),
    ):
        row = {"model": label, **_common_sbc_fields(run)}
        raw_path = run / "posterior_test_raw.npz"
        if raw_path.exists():
            try:
                raw = np.load(raw_path)
                row.update({f"L_{k}": v for k, v in _trajectory_metrics(
                    np.asarray(raw["L_test"], dtype=float),
                    np.asarray(raw["samples_L"], dtype=float),
                ).items()})
            except (OSError, ValueError, zipfile.BadZipFile):
                # A partially copied NPZ may lack its central directory even
                # though the run's compact summaries are complete. Preserve
                # the median RMSE available in that summary and leave metrics
                # requiring posterior draws unset.
                summary_path = run / "posterior_test_summary.csv"
                if not summary_path.exists():
                    raise
                summary = pd.read_csv(summary_path)
                row["L_rmse_median"] = float(np.sqrt(np.mean(
                    (summary["L_q50"] - summary["L_true"]) ** 2
                )))
        else:
            fm = _read_json(run / "flow_matching_metrics.json")
            row.update({
                "L_rmse_median": fm.get("L", {}).get("rmse_median"),
                "L_width95": fm.get("L", {}).get("mean_width95"),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def _reference_fit(
    samples: np.ndarray, dates: pd.DatetimeIndex, reference: pd.Series
) -> dict[str, float]:
    common = reference.index.intersection(dates)
    positions = dates.get_indexer(common)
    draws = samples[:, positions]
    truth = reference.loc[common].to_numpy(dtype=float)
    q05, q50, q95 = _quantiles(draws)
    return {
        "n_days": int(len(common)),
        "rmse_reference_median": float(np.sqrt(np.mean((q50 - truth) ** 2))),
        "mae_reference_median": float(np.mean(np.abs(q50 - truth))),
        "reference_in_90_band": float(np.mean((truth >= q05) & (truth <= q95))),
        "mean_width90": float(np.mean(q95 - q05)),
    }


def _summary_reference_fit(mcmc: pd.DataFrame, reference: pd.Series) -> dict[str, float]:
    _validate_mcmc_quantile_contract(mcmc)
    m = mcmc.set_index("date")
    common = m.index.intersection(reference.index)
    m = m.loc[common]
    truth = reference.loc[common].to_numpy(dtype=float)
    center = m["center"].to_numpy(dtype=float)
    lower = m["lower"].to_numpy(dtype=float)
    upper = m["upper"].to_numpy(dtype=float)
    return {
        "n_days": int(len(common)),
        "rmse_reference_median": float(np.sqrt(np.mean((center - truth) ** 2))),
        "mae_reference_median": float(np.mean(np.abs(center - truth))),
        "reference_in_90_band": float(np.mean((truth >= lower) & (truth <= upper))),
        "mean_width90": float(np.mean(upper - lower)),
    }


def _samples_vs_summary(samples: np.ndarray, summary: pd.DataFrame) -> dict[str, float]:
    _validate_mcmc_quantile_contract(summary)
    q05, q50, q95 = _quantiles(samples)
    s50 = summary["center"].to_numpy(dtype=float)
    s05 = summary["lower"].to_numpy(dtype=float)
    s95 = summary["upper"].to_numpy(dtype=float)
    intersection = np.maximum(0.0, np.minimum(q95, s95) - np.maximum(q05, s05))
    union = np.maximum(q95, s95) - np.minimum(q05, s05)
    return {
        "n_days": int(samples.shape[1]),
        "median_rmse": float(np.sqrt(np.mean((q50 - s50) ** 2))),
        "median_mae": float(np.mean(np.abs(q50 - s50))),
        "mean_90_band_overlap": float(np.mean(intersection / np.maximum(union, 1e-12))),
        "mcmc_to_model_width90_ratio": float(
            np.mean((s95 - s05) / np.maximum(q95 - q05, 1e-12))
        ),
    }


def _pairwise_posterior(
    left: np.ndarray, right: np.ndarray, n_grid: int | None = 500
) -> dict[str, float]:
    n_days = min(left.shape[1], right.shape[1])
    left = left[:, :n_days]
    right = right[:, :n_days]
    l05, l50, l95 = _quantiles(left)
    r05, r50, r95 = _quantiles(right)
    intersection = np.maximum(0.0, np.minimum(l95, r95) - np.maximum(l05, r05))
    union = np.maximum(l95, r95) - np.minimum(l05, r05)
    width_ratio = np.mean((r95 - r05) / np.maximum(l95 - l05, 1e-12))

    q = np.linspace(0.001, 0.999, n_grid or 500)
    lq = np.quantile(left, q, axis=0)
    rq = np.quantile(right, q, axis=0)
    wasserstein = np.mean(np.abs(lq - rq), axis=0)
    return {
        "n_days": int(n_days),
        "median_rmse": float(np.sqrt(np.mean((l50 - r50) ** 2))),
        "median_mae": float(np.mean(np.abs(l50 - r50))),
        "mean_wasserstein_1d": float(np.mean(wasserstein)),
        "mean_90_band_overlap": float(np.mean(intersection / np.maximum(union, 1e-12))),
        "right_to_left_width90_ratio": float(width_ratio),
    }


def build_swiss_table(
    bayesflow: PosteriorSamples,
    bayesflow_transformer: PosteriorSamples,
    flow_matching: PosteriorSamples,
    simformer: PosteriorSamples,
    R_ref: pd.Series,
    I_ref: pd.Series,
    r_mcmc: pd.DataFrame,
    i_mcmc: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for target, b_raw, t_raw, f_raw, s_raw, ref, mcmc in (
        (
            "R", bayesflow.R, bayesflow_transformer.R, flow_matching.R,
            simformer.R, R_ref, r_mcmc,
        ),
        (
            "I", bayesflow.I, bayesflow_transformer.I, flow_matching.I,
            simformer.I, I_ref, i_mcmc,
        ),
    ):
        dates, b, s, m, cropped_ref = _common_target_data(
            b_raw, s_raw, mcmc, ref
        )
        f_dates = _latent_dates(f_raw.shape[1])
        t_dates = _latent_dates(t_raw.shape[1])
        common = dates.intersection(f_dates).intersection(t_dates)
        keep = dates.get_indexer(common)
        dates = common
        b = b[:, keep]
        s = s[:, keep]
        m = m.set_index("date").reindex(common)
        m.index.name = "date"
        m = m.reset_index()
        cropped_ref = cropped_ref.loc[common]
        f = f_raw[:, f_dates.get_indexer(common)]
        t = t_raw[:, t_dates.get_indexer(common)]
        for model, samples in (
            (bayesflow, b), (bayesflow_transformer, t),
            (flow_matching, f), (simformer, s),
        ):
            rows.append({
                "comparison": "model_vs_RI_true_poisson_median",
                "model": model.label,
                "target": target,
                **_reference_fit(samples, dates, cropped_ref),
            })
        rows.append({
            "comparison": "bayesflow_cnn_vs_bayesflow_transformer",
            "model": f"{bayesflow.label} vs {bayesflow_transformer.label}",
            "target": target,
            **_pairwise_posterior(b, t),
        })
        rows.append({
            "comparison": "bayesflow_vs_all_conditional_fm",
            "model": f"{bayesflow.label} vs {simformer.label}",
            "target": target,
            **_pairwise_posterior(b, s),
        })
        rows.append({
            "comparison": "bayesflow_vs_direct_flow_matching",
            "model": f"{bayesflow.label} vs {flow_matching.label}",
            "target": target,
            **_pairwise_posterior(b, f),
        })
        rows.append({
            "comparison": "mean_MCMC_summary_vs_RI_true_poisson_median",
            "model": "Mean MCMC posterior summary",
            "target": target,
            **_summary_reference_fit(m, cropped_ref),
        })
        for model, samples in (
            (bayesflow, b), (bayesflow_transformer, t),
            (flow_matching, f), (simformer, s),
        ):
            rows.append({
                "comparison": "model_vs_mean_MCMC_summary",
                "model": model.label,
                "target": target,
                **_samples_vs_summary(samples, m),
            })
    return pd.DataFrame(rows)


def plot_sigma_extension(
    fixed: PosteriorSamples,
    inferred: PosteriorSamples,
    r_mcmc: pd.DataFrame,
    i_mcmc: pd.DataFrame,
    sigma_lo: float,
    sigma_hi: float,
    fixed_sigma: float,
    out: Path,
) -> None:
    if inferred.sigma is None:
        raise ValueError("inferred-sigma posterior did not return sigma samples")
    fig, axes = plt.subplots(
        3, 1, figsize=(DOUBLE_COLUMN_FIGSIZE[0], 5.8),
        gridspec_kw={"height_ratios": [1, 1, 0.8]},
    )
    for ax, f_raw, s_raw, mcmc, ylabel in (
        (axes[0], fixed.R, inferred.R, r_mcmc, r"$R_{e,t}$"),
        (axes[1], fixed.I, inferred.I, i_mcmc, "infections"),
    ):
        f_dates = _latent_dates(f_raw.shape[1])
        s_dates = _latent_dates(s_raw.shape[1])
        m_dates = pd.DatetimeIndex(mcmc["date"])
        dates = f_dates.intersection(s_dates).intersection(m_dates)
        if dates.empty:
            raise ValueError("fixed, inferred-sigma, and MCMC curves have no common dates")
        f = f_raw[:, f_dates.get_indexer(dates)]
        s = s_raw[:, s_dates.get_indexer(dates)]
        m = mcmc.set_index("date").reindex(dates)
        _plot_band(
            ax, dates, f, label=r"BayesFlow, fixed $\sigma$",
            color=COLORS["fixed"],
        )
        _plot_band(
            ax, dates, s, label=r"BayesFlow, inferred $\sigma$",
            color=COLORS["sigma"],
        )
        n_rep = int(m["n_mcmc_replicates"].iloc[0])
        ax.fill_between(
            dates,
            m["lower"].to_numpy(dtype=float),
            m["upper"].to_numpy(dtype=float),
            color=COLORS["mcmc"],
            alpha=0.12,
            linewidth=0,
            label=f"MCMC 90% interval (mean of {n_rep} runs)",
        )
        ax.plot(
            dates, m["center"], color=COLORS["mcmc"], lw=1.7,
            label=f"MCMC median (mean of {n_rep} runs)",
        )
        ax.set_ylabel(ylabel)
        ax.legend(ncol=2, loc="upper left")
        _format_dates(ax)
    ax = axes[2]
    ax.hist(inferred.sigma, bins=35, density=True, color=COLORS["sigma"], alpha=0.65,
            label="Swiss posterior")
    med = float(np.median(inferred.sigma))
    q05, q95 = np.quantile(
        inferred.sigma, [POSTERIOR_LOWER_Q, POSTERIOR_UPPER_Q]
    )
    ax.axvline(med, color=COLORS["sigma"], lw=1.7,
               label=f"posterior median {med:.3f} (90%: {q05:.3f}-{q95:.3f})")
    ax.set_xlabel(r"AR(1) innovation standard deviation $\sigma$")
    ax.set_ylabel("density")
    ax.legend(ncol=2)
    fig.suptitle(
        "Extension: marginalizing uncertainty in the AR(1) innovation standard deviation"
    )
    fig.tight_layout()
    _save_figure(fig, out)


def build_sigma_table(
    fixed: PosteriorSamples,
    inferred: PosteriorSamples,
    fixed_run: Path,
    sigma_run: Path,
) -> pd.DataFrame:
    if inferred.sigma is None:
        raise ValueError("missing inferred sigma samples")
    metrics = _read_json(sigma_run / "sbc_ou_li_metrics.json").get("sigma", {})
    fixed_config = _read_json(fixed_run / "config.json")
    inferred_config = _read_json(sigma_run / "config.json")
    rows = []
    for target, f, s in (("R", fixed.R, inferred.R), ("I", fixed.I, inferred.I)):
        pair = _pairwise_posterior(f, s)
        rows.append({
            "target": target,
            "inferred_to_fixed_width90_ratio": pair["right_to_left_width90_ratio"],
            "median_rmse_between_models": pair["median_rmse"],
            "simulation_sigma_rmse": metrics.get("rmse"),
            "simulation_sigma_coverage90": metrics.get("coverage_multi", {}).get("0.90"),
            "simulation_sigma_coverage95": metrics.get("cov95"),
            "real_sigma_median": float(np.median(inferred.sigma)),
            "real_sigma_q05": float(np.quantile(inferred.sigma, POSTERIOR_LOWER_Q)),
            "real_sigma_q95": float(np.quantile(inferred.sigma, POSTERIOR_UPPER_Q)),
            "fixed_mean_kind": fixed_config.get("mean_kind"),
            "inferred_mean_kind": inferred_config.get("mean_kind"),
            "fixed_embedding": fixed_config.get("embedding"),
            "inferred_embedding": inferred_config.get("embedding"),
            "comparison_is_controlled": bool(
                fixed_config.get("mean_kind") == inferred_config.get("mean_kind")
                and fixed_config.get("embedding") == inferred_config.get("embedding")
                and fixed_config.get("density_estimator")
                == inferred_config.get("density_estimator")
            ),
        })
    return pd.DataFrame(rows)


def plot_ar1_hyperparameter_extension(
    fixed: PosteriorSamples,
    inferred: PosteriorSamples,
    r_mcmc: pd.DataFrame,
    i_mcmc: pd.DataFrame,
    run_config: dict[str, Any],
    out: Path,
) -> None:
    """Plot Swiss trajectories and inferred AR(1) scalar posteriors.

    The trajectory panels deliberately mirror ``plot_sigma_extension``. Scalar
    targets are ordered exactly as in training: phi followed by log-sigma.
    """
    scalar_panels: list[tuple[str, np.ndarray, float, float, float, str]] = []
    if bool(run_config.get("infer_phi")):
        if inferred.phi is None:
            raise ValueError("inferred-phi checkpoint did not return phi samples")
        scalar_panels.append((
            r"AR(1) persistence $\phi$",
            inferred.phi,
            float(run_config["phi_lo"]),
            float(run_config["phi_hi"]),
            float(run_config.get("phi", 0.95)),
            COLORS["phi"],
        ))
    if bool(run_config.get("infer_sigma")):
        if inferred.sigma is None:
            raise ValueError("inferred-sigma checkpoint did not return sigma samples")
        scalar_panels.append((
            r"AR(1) innovation standard deviation $\sigma$",
            inferred.sigma,
            float(run_config["sigma_lo"]),
            float(run_config["sigma_hi"]),
            float(run_config.get("sigma", 0.08)),
            COLORS["sigma"],
        ))
    if not scalar_panels:
        raise ValueError("extension run infers neither phi nor sigma")

    inferred_color = (
        COLORS["phi_sigma"] if len(scalar_panels) == 2 else COLORS["phi"]
    )
    if len(scalar_panels) == 2:
        inferred_curve_label = r"BayesFlow, inferred $\phi,\sigma$"
    else:
        inferred_curve_label = r"BayesFlow, inferred $\phi$"
    nrows = 2 + len(scalar_panels)
    heights = [1.0, 1.0] + [0.78] * len(scalar_panels)
    figure_height = 5.8 if nrows == 3 else 7.0
    fig, axes = plt.subplots(
        nrows, 1, figsize=(DOUBLE_COLUMN_FIGSIZE[0], figure_height),
        gridspec_kw={"height_ratios": heights},
    )
    for ax, f_raw, s_raw, mcmc, ylabel in (
        (axes[0], fixed.R, inferred.R, r_mcmc, r"$R_{e,t}$"),
        (axes[1], fixed.I, inferred.I, i_mcmc, "infections"),
    ):
        f_dates = _latent_dates(f_raw.shape[1])
        s_dates = _latent_dates(s_raw.shape[1])
        m_dates = pd.DatetimeIndex(mcmc["date"])
        dates = f_dates.intersection(s_dates).intersection(m_dates)
        if dates.empty:
            raise ValueError("fixed, inferred-parameter, and MCMC curves have no common dates")
        f = f_raw[:, f_dates.get_indexer(dates)]
        s = s_raw[:, s_dates.get_indexer(dates)]
        m = mcmc.set_index("date").reindex(dates)
        _plot_band(
            ax, dates, f, label=r"BayesFlow, fixed $\phi,\sigma$",
            color=COLORS["fixed"],
        )
        _plot_band(
            ax, dates, s, label=inferred_curve_label,
            color=inferred_color,
        )
        n_rep = int(m["n_mcmc_replicates"].iloc[0])
        ax.fill_between(
            dates,
            m["lower"].to_numpy(dtype=float),
            m["upper"].to_numpy(dtype=float),
            color=COLORS["mcmc"], alpha=0.12, linewidth=0,
            label=f"MCMC 90% interval (mean of {n_rep} runs)",
        )
        ax.plot(
            dates, m["center"], color=COLORS["mcmc"], lw=1.7,
            label=f"MCMC median (mean of {n_rep} runs)",
        )
        ax.set_ylabel(ylabel)
        ax.legend(ncol=2, loc="upper left")
        _format_dates(ax)

    for ax, (xlabel, samples, prior_lo, prior_hi, fixed_value, color) in zip(
        axes[2:], scalar_panels
    ):
        ax.hist(
            samples, bins=35, density=True, color=color, alpha=0.65,
            label="Swiss posterior",
        )
        median = float(np.median(samples))
        q05, q95 = np.quantile(samples, [POSTERIOR_LOWER_Q, POSTERIOR_UPPER_Q])
        ax.axvline(
            median, color=color, lw=1.8,
            label=f"posterior median {median:.3f} (90%: {q05:.3f}-{q95:.3f})",
        )
        ax.axvline(
            fixed_value, color=COLORS["reference"], lw=1.3, ls="--",
            label=f"fixed-model value {fixed_value:.2f}",
        )
        ax.set_xlim(prior_lo, prior_hi)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density")
        ax.legend(ncol=3, loc="upper left")

    if len(scalar_panels) == 2:
        title = "Extension: jointly inferring AR(1) persistence and innovation scale"
    else:
        title = "Extension: inferring the AR(1) persistence parameter"
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, out)


def build_ar1_hyperparameter_table(
    fixed: PosteriorSamples,
    runs: list[tuple[PosteriorSamples, Path]],
) -> pd.DataFrame:
    """Summarize trajectory sensitivity and scalar recovery for AR(1) extensions."""
    rows: list[dict[str, Any]] = []
    for samples, run in runs:
        cfg = _read_json(run / "config.json")
        metrics = _read_json(run / "sbc_ou_li_metrics.json")
        r_pair = _pairwise_posterior(fixed.R, samples.R)
        i_pair = _pairwise_posterior(fixed.I, samples.I)
        row: dict[str, Any] = {
            "model": samples.label,
            "infer_phi": bool(cfg.get("infer_phi")),
            "infer_sigma": bool(cfg.get("infer_sigma")),
            "R_width90_ratio_vs_fixed": r_pair["right_to_left_width90_ratio"],
            "I_width90_ratio_vs_fixed": i_pair["right_to_left_width90_ratio"],
            "R_median_rmse_vs_fixed": r_pair["median_rmse"],
            "I_median_rmse_vs_fixed": i_pair["median_rmse"],
        }
        for name, posterior_values in (("phi", samples.phi), ("sigma", samples.sigma)):
            scalar_metrics = metrics.get(name)
            if not isinstance(scalar_metrics, dict) or posterior_values is None:
                continue
            row.update({
                f"simulation_{name}_rmse": scalar_metrics.get("rmse_median"),
                f"simulation_{name}_coverage90": scalar_metrics.get("coverage_90"),
                f"simulation_{name}_coverage95": scalar_metrics.get("coverage_95"),
                f"real_{name}_median": float(np.median(posterior_values)),
                f"real_{name}_q05": float(np.quantile(posterior_values, POSTERIOR_LOWER_Q)),
                f"real_{name}_q95": float(np.quantile(posterior_values, POSTERIOR_UPPER_Q)),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def _intervention_mean_latent(spec: dict[str, Any]) -> np.ndarray:
    """Return the exact deterministic exp(mu_t) used on the latent grid."""
    mu_pre = math.log(spec["R_pre"])
    delta = math.log(spec["R_pre"]) - math.log(spec["R_post"])
    mu = make_intervention_mean_curve(
        N_DYN,
        int(spec["change_day"]) + (K_m - 1),
        mu_pre=mu_pre,
        delta=delta,
        ramp=int(spec.get("ramp", 1)),
        mode=spec["mode"],
        hold=int(spec.get("hold", 14)),
        decay=int(spec.get("decay", 14)),
    )
    return np.exp(mu)


def _intervention_curve(spec: dict[str, Any]) -> np.ndarray:
    """Return exp(mu_t) over observed dates for the scenario overview."""
    return _intervention_mean_latent(spec)[K_m - 1:K_m - 1 + T]


def build_intervention_table(run: Path) -> pd.DataFrame:
    rows = []
    for scenario, spec in SCENARIOS.items():
        metrics_path = run / scenario / "metrics.json"
        if spec.get("type") != "ou_intervention" or not metrics_path.exists():
            continue
        metrics = _read_json(metrics_path)
        inter = metrics["intervention"]
        bw = inter["break_window_R"]
        lag50 = inter.get("detection_lag_50", {})
        lag90 = inter.get("detection_lag_90", {})
        rows.append({
            "scenario": scenario,
            "mode": spec["mode"],
            "R_pre": spec["R_pre"],
            "R_post": spec["R_post"],
            "log_drop": math.log(spec["R_pre"]) - math.log(spec["R_post"]),
            "ramp_days": spec.get("ramp", 1),
            "hold_days": spec.get("hold"),
            "recovery_days": spec.get("decay"),
            "R_rmse": metrics["R"]["rmse"],
            "R_coverage90": metrics["R"]["coverage_90"],
            "logI_rmse": metrics["log1p_I"]["rmse"],
            "logI_coverage90": metrics["log1p_I"]["coverage_90"],
            "lag50_median_days": lag50.get("median_lag_days"),
            "lag90_median_days": lag90.get("median_lag_days"),
            "lag90_detect_fraction": lag90.get("detect_fraction"),
            "peak_signed_bias": bw.get("peak_signed_bias"),
            "post14_bias_integral": bw.get("bias_integral_post14"),
            "width_at_break_to_baseline": bw.get("width_inflation_ratio"),
            "posterior_numerically_unstable": bool(
                not np.isfinite(metrics["R"]["mean_width_95"])
                or metrics["R"]["mean_width_95"] > 1e3
            ),
        })
    return pd.DataFrame(rows).sort_values("scenario")


def build_paired_intervention_table(
    bayesflow_run: Path, flow_matching_run: Path | None
) -> pd.DataFrame:
    """Combine like-for-like full intervention evaluations with a method column."""
    blocks = []
    for method, run in (
        ("BayesFlow CNN-LSTM + MAF", bayesflow_run),
        ("Direct conditional flow matching", flow_matching_run),
    ):
        if run is None:
            continue
        block = build_intervention_table(run)
        block.insert(0, "method", method)
        blocks.append(block)
    if not blocks:
        return pd.DataFrame()
    combined = pd.concat(blocks, ignore_index=True)
    if flow_matching_run is not None:
        counts = combined.groupby("scenario")["method"].nunique()
        paired_scenarios = counts[counts == 2].index
        combined = combined[combined["scenario"].isin(paired_scenarios)]
    return combined.sort_values(["scenario", "method"])


def plot_intervention_design(table: pd.DataFrame, out: Path) -> None:
    dates = pd.date_range(OBSERVED_START, periods=T, freq="D")
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_FIGSIZE[0], 3.4))
    for i, scenario in enumerate(table["scenario"]):
        spec = SCENARIOS[scenario]
        curve = _intervention_curve(spec)
        stress = scenario in {"O5", "O6", "O7", "O8"}
        ax.plot(dates, curve, lw=1.6 if not stress else 1.1,
                ls="-" if not stress else "--", alpha=0.95 if not stress else 0.65,
                label=scenario)
    ax.axvline(pd.Timestamp(OBSERVED_START) + pd.Timedelta(days=50),
               color="#777777", ls="--", lw=0.9, label="intervention day")
    ax.set_ylabel(r"mean $R_{e,t}=\exp(\mu_t)$")
    ax.set_xlabel("date")
    ax.set_title("OU intervention scenarios: deterministic mean curves")
    ax.legend(ncol=5, loc="upper right")
    _format_dates(ax)
    fig.tight_layout()
    _save_figure(fig, out)


def plot_intervention_performance(table: pd.DataFrame, out: Path) -> None:
    x = np.arange(len(table))
    fig, axes = plt.subplots(
        2, 2, figsize=(DOUBLE_COLUMN_FIGSIZE[0], 5.2), sharex=True
    )
    panels = (
        ("R_rmse", "R median RMSE", None),
        ("R_coverage90", "R empirical 90% coverage", 0.9),
        ("lag90_median_days", "median lag to 90% transition (days)", None),
        ("width_at_break_to_baseline", "95% width at break / baseline", 1.0),
    )
    colors = ["#4c78a8" if s in {"O1", "O2", "O3", "O4"} else "#e45756"
              for s in table["scenario"]]
    for ax, (column, ylabel, reference) in zip(axes.flat, panels):
        values = table[column].astype(float).copy()
        unstable = table["posterior_numerically_unstable"].astype(bool).to_numpy()
        if column == "width_at_break_to_baseline":
            values.loc[unstable] = np.nan
        ax.bar(x, values, color=colors, alpha=0.85)
        if column == "width_at_break_to_baseline":
            for position in x[unstable]:
                ax.text(position, 0.03, "unstable", rotation=90, ha="center", va="bottom",
                        fontsize=8, color="#8b0000")
        if reference is not None:
            ax.axhline(reference, color="#333333", ls=":", lw=1)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, table["scenario"])
    fig.suptitle("BayesFlow recovery under OU mean-shift interventions")
    fig.tight_layout()
    _save_figure(fig, out)


def _load_discrete_posterior(checkpoint: Path) -> Any:
    with checkpoint.open("rb") as handle:
        posterior = CPUUnpickler(handle).load()
    _repair_legacy_embedding(posterior)
    posterior.posterior_estimator.to("cpu").eval()
    return posterior


def _intervention_draws(
    posterior: Any,
    spec: dict[str, Any],
    config: dict[str, Any],
    n_post: int,
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached["R_samples"].shape[0] >= n_post:
            return (
                cached["R_true"], cached["I_true"],
                cached["R_samples"][:n_post], cached["I_samples"][:n_post],
            )

    args = SimpleNamespace(
        n_test=1,
        lam0=float(config.get("lam0", 120.0)),
        observation=config.get("observation", "poisson"),
        gamma=config.get("gamma"),
        seed=int(config.get("seed", 123)),
        phi=float(config.get("phi", 0.95)),
        sigma=float(config.get("sigma", 0.08)),
    )
    L, I, D, _, _, _ = generate_scenario_data(spec, args)
    D_eval = apply_reporting_scenario(D, config.get("reporting", "complete"))
    with torch.no_grad():
        draws = posterior.sample(
            (n_post,), x=D_eval[0].cpu(), show_progress_bars=False
        ).cpu().numpy()
    R_true = np.exp(L[0].cpu().numpy())
    I_true = I[0].cpu().numpy()
    R_samples = np.exp(draws[:, :N_DYN])
    I_samples = np.expm1(draws[:, N_DYN:2 * N_DYN]).clip(min=0.0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        R_true=R_true,
        I_true=I_true,
        R_samples=R_samples,
        I_samples=I_samples,
    )
    return R_true, I_true, R_samples, I_samples


def _limit_extreme_posterior_axis(
    ax: plt.Axes, truth: np.ndarray, samples: np.ndarray
) -> bool:
    """Keep stress-test plots legible while explicitly marking clipped tails."""
    q05, q50, q95 = _quantiles(samples)
    ordinary = np.concatenate([truth, q05, q50])
    ceiling = max(float(np.quantile(ordinary, 0.995)) * 1.25, 1e-6)
    if np.nanmax(q95) <= 4.0 * ceiling:
        return False
    ax.set_ylim(bottom=0.0, top=ceiling)
    ax.text(
        0.99, 0.96, "upper posterior tail exceeds displayed range",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        color="#8b0000",
    )
    return True


def plot_intervention_trajectory(
    scenario: str,
    spec: dict[str, Any],
    R_true: np.ndarray,
    I_true: np.ndarray,
    R_samples: np.ndarray,
    I_samples: np.ndarray,
    out: Path,
    *,
    posterior_label: str = "BayesFlow 90% posterior",
    posterior_color: str = COLORS["bayesflow"],
) -> None:
    mean_R = _intervention_mean_latent(spec)
    n = min(
        len(mean_R), len(R_true), len(I_true),
        R_samples.shape[1], I_samples.shape[1],
    )
    dates = _latent_dates(n)
    change_date = pd.Timestamp(OBSERVED_START) + pd.Timedelta(days=int(spec["change_day"]))
    fig, axes = plt.subplots(
        3, 1, figsize=(DOUBLE_COLUMN_FIGSIZE[0], 6.0), sharex=True
    )

    axes[0].plot(
        dates,
        mean_R[:n],
        color=COLORS["reference"],
        lw=1.8,
        label=r"deterministic mean $\exp(\mu_t)$",
    )
    axes[0].axvline(
        change_date,
        color="#777777",
        lw=1.0,
        ls="--",
        label="intervention begins",
    )
    axes[0].set_ylabel(r"mean $R_{e,t}=\exp(\mu_t)$")
    axes[0].legend(ncol=2, loc="center left")

    for ax, truth, samples, ylabel in (
        (axes[1], R_true[:n], R_samples[:, :n], r"$R_{e,t}$"),
        (axes[2], I_true[:n], I_samples[:, :n], "infections"),
    ):
        _plot_band(
            ax, dates, samples, label=posterior_label,
            color=posterior_color, alpha=0.22,
        )
        ax.plot(dates, truth, color=COLORS["reference"], lw=1.4, label="actual trajectory")
        ax.axvline(change_date, color="#777777", lw=1.0, ls="--", label="intervention begins")
        ax.set_ylabel(ylabel)
        _limit_extreme_posterior_axis(ax, truth, samples)
        ax.legend(ncol=3, loc="upper left")
    axes[2].set_xlabel("date")
    _format_dates(axes[2])
    fig.suptitle("Intervention Simulation")
    fig.tight_layout()
    _save_figure(fig, out)


def build_intervention_trajectory_plots(
    run: Path,
    checkpoint: Path,
    table: pd.DataFrame,
    n_post: int,
    cache: Path,
    figures: Path,
) -> None:
    config = _read_json(run / "config.json")
    if config.get("model") != "discrete_nf":
        raise ValueError("per-scenario plotting currently expects a discrete_nf checkpoint")
    posterior = _load_discrete_posterior(checkpoint)
    completed = set(table["scenario"])
    scenarios = [
        scenario for scenario, spec in SCENARIOS.items()
        if spec.get("type") == "ou_intervention"
    ]
    for scenario in scenarios:
        spec = SCENARIOS[scenario]
        R_true, I_true, R_samples, I_samples = _intervention_draws(
            posterior, spec, config, n_post, cache / f"{scenario}.npz"
        )
        plot_intervention_trajectory(
            scenario, spec, R_true, I_true, R_samples, I_samples,
            figures / f"intervention_{scenario}",
        )
        if scenario not in completed:
            print(
                f"  note: plotted {scenario}, but it has no aggregate metrics in {run}"
            )


def _flow_intervention_draws(
    model: LIFlowMatchingPosterior,
    spec: dict[str, Any],
    simulation_config: dict[str, Any],
    n_post: int,
    n_steps: int,
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached["R_samples"].shape[0] >= n_post:
            return (
                cached["R_true"], cached["I_true"],
                cached["R_samples"][:n_post], cached["I_samples"][:n_post],
            )

    args = SimpleNamespace(
        n_test=1,
        lam0=float(simulation_config.get("lam0", 120.0)),
        observation=simulation_config.get("observation", "poisson"),
        gamma=simulation_config.get("gamma"),
        seed=int(simulation_config.get("seed", 123)),
        phi=float(simulation_config.get("phi", 0.95)),
        sigma=float(simulation_config.get("sigma", 0.08)),
    )
    L, I, D, _, _, _ = generate_scenario_data(spec, args)
    D_eval = apply_reporting_scenario(
        D, simulation_config.get("reporting", "complete")
    )
    with torch.no_grad():
        L_s, I_s = model.sample(
            D_eval[0], n_post, n_steps=n_steps, max_batch=128
        )
    R_true = np.exp(L[0].cpu().numpy())
    I_true = I[0].cpu().numpy()
    R_samples = np.exp(L_s.cpu().numpy())
    I_samples = I_s.cpu().numpy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        R_true=R_true,
        I_true=I_true,
        R_samples=R_samples,
        I_samples=I_samples,
    )
    return R_true, I_true, R_samples, I_samples


def build_flow_matching_intervention_plots(
    model: LIFlowMatchingPosterior,
    flow_run: Path,
    simulation_run: Path,
    n_post: int,
    n_steps: int,
    cache: Path,
    figures: Path,
) -> None:
    simulation_config = _read_json(simulation_run / "config.json")
    for scenario, spec in SCENARIOS.items():
        if spec.get("type") != "ou_intervention":
            continue
        R_true, I_true, R_samples, I_samples = _flow_intervention_draws(
            model,
            spec,
            simulation_config,
            n_post,
            n_steps,
            cache / f"{scenario}.npz",
        )
        plot_intervention_trajectory(
            scenario,
            spec,
            R_true,
            I_true,
            R_samples,
            I_samples,
            figures / f"intervention_{scenario}_flow_matching",
            posterior_label="Direct flow matching 90% posterior",
            posterior_color=COLORS["flow_matching"],
        )


def _write_table(frame: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(stem.with_suffix(".csv"), index=False)
    latex = frame.to_latex(index=False, float_format=lambda x: f"{x:.3f}")
    stem.with_suffix(".tex").write_text(latex)


def _copy_figure_pair(source_stem: Path, destination_stem: Path) -> None:
    destination_stem.parent.mkdir(parents=True, exist_ok=True)
    source = source_stem.with_suffix(".pdf")
    if source.exists():
        shutil.copy2(source, destination_stem.with_suffix(".pdf"))


def build_main_swiss_table(
    swiss: pd.DataFrame, runtime_run: Path | None
) -> pd.DataFrame:
    """Publication table restricted to the two comparable principal estimators."""
    models = {"BayesFlow CNN-LSTM + MAF", "Direct conditional flow matching"}
    ref = swiss[
        swiss["comparison"].eq("model_vs_RI_true_poisson_median")
        & swiss["model"].isin(models)
    ][[
        "model", "target", "n_days", "rmse_reference_median",
        "mae_reference_median", "reference_in_90_band", "mean_width90",
    ]]
    mcmc = swiss[
        swiss["comparison"].eq("model_vs_mean_MCMC_summary")
        & swiss["model"].isin(models)
    ][[
        "model", "target", "median_rmse", "median_mae", "mean_90_band_overlap",
        "mcmc_to_model_width90_ratio",
    ]].rename(columns={
        "median_rmse": "rmse_mcmc_median",
        "median_mae": "mae_mcmc_median",
    })
    main = ref.merge(mcmc, on=["model", "target"], how="left")
    main["sampling_seconds_2000"] = np.nan
    if runtime_run is not None:
        runtime_path = runtime_run / "runtime_summary.csv"
        if runtime_path.exists():
            runtime = pd.read_csv(runtime_path)
            runtime = runtime[runtime["n_samples"].eq(2000)].copy()
            kind_to_model = {
                "bayesflow": "BayesFlow CNN-LSTM + MAF",
                "flow_matching": "Direct conditional flow matching",
            }
            runtime["model"] = runtime["kind"].map(kind_to_model)
            seconds = runtime.groupby("model")["median_seconds"].mean()
            main["sampling_seconds_2000"] = main["model"].map(seconds)
    return main.sort_values(["target", "model"])


def integrate_supporting_evaluations(
    *,
    paired_run: Path | None,
    length_run: Path | None,
    ode_run: Path | None,
    figures: Path,
    tables: Path,
) -> None:
    """Copy inference-only evaluation outputs into stable paper-artifact names."""
    if paired_run is not None:
        paired = paired_run / "paired_t100_summary.csv"
        if not paired.exists():
            raise FileNotFoundError(paired)
        paired_frame = pd.read_csv(paired)
        _write_table(paired_frame, tables / "simulated_comparison_paired_t100_raw")
        display = paired_frame[[
            "model", "channel", "rmse_median", "crps", "coverage90",
            "coverage95", "width90", "rank_ks",
        ]].copy()
        display["channel"] = display["channel"].replace({"log1p_I": "log(1+I)"})
        _write_table(display, tables / "simulated_comparison_paired_t100")
        _copy_figure_pair(
            paired_run / "figures" / "paired_t100_metrics",
            figures / "paired_t100_metrics",
        )
        _copy_figure_pair(
            paired_run / "figures" / "paired_t100_recovery",
            figures / "paired_t100_recovery",
        )
    if length_run is not None:
        summary = length_run / "length_sweep_summary.csv"
        if not summary.exists():
            raise FileNotFoundError(summary)
        _write_table(pd.read_csv(summary), tables / "flow_matching_length_sweep")
        _copy_figure_pair(
            length_run / "plots" / "length_main",
            figures / "flow_matching_length_sweep",
        )
    if ode_run is not None:
        summary = ode_run / "ode_sensitivity.csv"
        if not summary.exists():
            raise FileNotFoundError(summary)
        _write_table(pd.read_csv(summary), tables / "flow_matching_ode_sensitivity")
        _copy_figure_pair(
            ode_run / "figures" / "ode_sensitivity",
            figures / "flow_matching_ode_sensitivity",
        )


def _mcmc_manifest(r_path: Path, i_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for target, path in (("R", r_path), ("I", i_path)):
        frame = pd.read_csv(path)
        mcmc = frame[frame["method"].eq("MCMC")].copy()
        pivot = mcmc.pivot(index="date", columns="isim", values="center")
        out[target] = {
            "posterior_quantiles": {
                "lower": POSTERIOR_LOWER_Q,
                "center": POSTERIOR_CENTER_Q,
                "upper": POSTERIOR_UPPER_Q,
                "central_coverage": POSTERIOR_COVERAGE,
            },
            "methods": sorted(frame["method"].dropna().unique().tolist()),
            "isims": sorted(frame["isim"].dropna().unique().tolist()),
            "date_min": str(frame["date"].min()),
            "date_max": str(frame["date"].max()),
            "n_rows": int(len(frame)),
            "median_between_isim_daily_sd_MCMC_center": float(pivot.std(axis=1).median()),
            "max_between_isim_daily_sd_MCMC_center": float(pivot.std(axis=1).max()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bayesflow-run",
        default="results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf",
        help="fixed-sigma BayesFlow run used as the main method",
    )
    parser.add_argument(
        "--bayesflow-transformer-run",
        default="results/2026-07-13-0223-sbi-ou-li-smooth-6909948",
        help="transformer-summary BayesFlow run used in Swiss comparison figures",
    )
    parser.add_argument(
        "--flow-matching-run",
        default="results/2026-07-12-1745-flow-matching-ou-li-6837651",
        help=("direct conditional flow-matching checkpoint and saved evaluations; "
              "the default matches the main BayesFlow simulator settings"),
    )
    parser.add_argument(
        "--flow-matching-steps", type=int, default=None,
        help="ODE steps for new flow-matching samples; defaults to the run config",
    )
    parser.add_argument(
        "--n-flow-post", type=int, default=500,
        help="flow-matching draws for simulated and intervention figures",
    )
    parser.add_argument(
        "--simformer-train-run",
        default="results/2026-07-10-1646-flow-matching-ou-li-6585720",
        help="full held-out Simformer-style evaluation run",
    )
    parser.add_argument(
        "--simformer-swiss-run",
        default="results/2026-07-11-2347-flow-matching-ou-li-simformer-swiss",
    )
    parser.add_argument(
        "--sigma-run",
        default="results/2026-07-11-1415-sbi-ou-li-flat-6663970",
    )
    parser.add_argument(
        "--sigma-fixed-run",
        default="results/2026-06-28-0945-sbi-ou-li-smooth-cnn_maf",
        help="fixed-sigma CNN/MAF comparison for the inferred-sigma extension",
    )
    parser.add_argument(
        "--phi-run",
        default="results/2026-07-14-1600-sbi-ou-li-smooth-7084010",
        help="CNN-LSTM + MAF run which infers phi while fixing sigma",
    )
    parser.add_argument(
        "--phi-sigma-run",
        default="results/2026-07-14-1600-sbi-ou-li-smooth-7084000",
        help="CNN-LSTM + MAF run which jointly infers phi and sigma",
    )
    parser.add_argument(
        "--intervention-run",
        default="results/scripted_intervention/2026-07-09-1534-discrete_nf-6422597",
    )
    parser.add_argument(
        "--europe-run",
        default="results/2026-06-22-1506-eu_li_ou",
        help="European BayesFlow application run containing posterior/*.csv",
    )
    parser.add_argument(
        "--europe-legacy-band-level",
        type=float,
        default=0.95,
        help=(
            "interval level represented by q05/q95 columns in legacy European "
            "exports without quantile metadata"
        ),
    )
    parser.add_argument(
        "--flow-intervention-run",
        default="",
        help=("full intervention evaluation from the current direct flow-matching "
              "checkpoint; leave empty rather than mixing an older checkpoint"),
    )
    parser.add_argument(
        "--paired-t100-run", default="",
        help="output of scripts/evaluate_paired_t100.py",
    )
    parser.add_argument(
        "--length-sweep-run", default="",
        help="output of scripts/eval_length_sweep_flow_matching.py",
    )
    parser.add_argument(
        "--ode-sensitivity-run", default="",
        help="output of scripts/evaluate_flow_ode_sensitivity.py",
    )
    parser.add_argument(
        "--runtime-run", default="",
        help="output of scripts/benchmark_posterior_runtime.py",
    )
    parser.add_argument("--reference-json", default="data/raw/RI_true_poisson.json")
    parser.add_argument("--mcmc-r-csv", default="data/raw/posterior_R_quantiles.csv")
    parser.add_argument("--mcmc-i-csv", default="data/raw/posterior_I_quantiles.csv")
    parser.add_argument("--n-real-samples", type=int, default=2000)
    parser.add_argument(
        "--n-intervention-post", type=int, default=500,
        help="posterior draws for each representative intervention trajectory",
    )
    parser.add_argument("--sim-indices", default="10,60,110,160")
    parser.add_argument("--output-dir", default="results/paper_artifacts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.n_real_samples = min(args.n_real_samples, 16)
        args.n_intervention_post = min(args.n_intervention_post, 16)
        args.n_flow_post = min(args.n_flow_post, 16)
        args.flow_matching_steps = min(args.flow_matching_steps or 2, 2)
        args.sim_indices = "0,1"
    if args.n_real_samples < 2:
        parser.error("--n-real-samples must be at least 2")
    if not 0.0 < args.europe_legacy_band_level < 1.0:
        parser.error("--europe-legacy-band-level must lie strictly between 0 and 1")

    seed_all(args.seed)
    _setup_style()
    output = _resolve(args.output_dir)
    figures = output / "figures"
    tables = output / "tables"
    cache = output / "cache"
    output.mkdir(parents=True, exist_ok=True)
    # Paper artifacts are vector-only. Remove stale raster copies from earlier
    # versions so downstream LaTeX cannot accidentally select a PNG.
    if figures.exists():
        for raster in figures.rglob("*.png"):
            raster.unlink()
    for obsolete in (
        output / "swiss_bayesflow_simformer.png",
        output / "swiss_bayesflow_simformer.pdf",
        figures / "swiss_bayesflow_simformer.png",
        figures / "swiss_bayesflow_simformer.pdf",
        tables / "simulated_comparison.csv",
        tables / "simulated_comparison.tex",
    ):
        obsolete.unlink(missing_ok=True)

    bayesflow_run = _resolve(args.bayesflow_run)
    bayesflow_transformer_run = _resolve(args.bayesflow_transformer_run)
    flow_matching_run = _resolve(args.flow_matching_run)
    simformer_train_run = _resolve(args.simformer_train_run)
    simformer_swiss_run = _resolve(args.simformer_swiss_run)
    sigma_run = _resolve(args.sigma_run)
    sigma_fixed_run = _resolve(args.sigma_fixed_run)
    phi_run = _resolve(args.phi_run)
    phi_sigma_run = _resolve(args.phi_sigma_run)
    intervention_run = _resolve(args.intervention_run)
    europe_run = _resolve(args.europe_run)
    flow_intervention_run = _resolve(args.flow_intervention_run) if args.flow_intervention_run else None
    paired_t100_run = _resolve(args.paired_t100_run) if args.paired_t100_run else None
    length_sweep_run = _resolve(args.length_sweep_run) if args.length_sweep_run else None
    ode_sensitivity_run = _resolve(args.ode_sensitivity_run) if args.ode_sensitivity_run else None
    runtime_run = _resolve(args.runtime_run) if args.runtime_run else None
    reference_json = _resolve(args.reference_json)
    r_mcmc_path = _resolve(args.mcmc_r_csv)
    i_mcmc_path = _resolve(args.mcmc_i_csv)
    flow_cfg = _read_json(flow_matching_run / "config.json")
    flow_steps = int(
        args.flow_matching_steps
        if args.flow_matching_steps is not None
        else flow_cfg.get("n_ode_steps", 50)
    )

    print("loading/sampling real-data posteriors ...")
    bayesflow = _sample_bayesflow_real(
        bayesflow_run,
        "BayesFlow CNN-LSTM + MAF",
        args.n_real_samples,
        cache / f"bayesflow_real_samples_{bayesflow_run.name}.npz",
    )
    bayesflow_transformer = _sample_bayesflow_real(
        bayesflow_transformer_run,
        "BayesFlow transformer + MAF",
        args.n_real_samples,
        cache / f"bayesflow_real_samples_{bayesflow_transformer_run.name}.npz",
    )
    flow_matching = _load_run_samples(
        flow_matching_run, "Direct conditional flow matching"
    )
    flow_model = _load_flow_matching_model(flow_matching_run)
    simformer = _load_run_samples(
        simformer_swiss_run, "All-conditional flow matching"
    )
    fixed_sigma = _sample_bayesflow_real(
        sigma_fixed_run,
        "BayesFlow fixed sigma",
        args.n_real_samples,
        cache / "sigma_fixed_real_samples.npz",
    )
    inferred_sigma = _sample_bayesflow_real(
        sigma_run,
        "BayesFlow inferred sigma",
        args.n_real_samples,
        cache / "sigma_inferred_real_samples.npz",
    )
    inferred_phi = _sample_bayesflow_real(
        phi_run,
        "BayesFlow inferred φ",
        args.n_real_samples,
        cache / f"bayesflow_real_samples_{phi_run.name}.npz",
    )
    inferred_phi_sigma = _sample_bayesflow_real(
        phi_sigma_run,
        "BayesFlow inferred φ and σ",
        args.n_real_samples,
        cache / f"bayesflow_real_samples_{phi_sigma_run.name}.npz",
    )
    fixed_ar1 = PosteriorSamples(
        label="BayesFlow fixed φ and σ",
        L=fixed_sigma.L,
        I=fixed_sigma.I,
    )
    R_ref, I_ref = _reference_medians(reference_json)
    r_mcmc = _mean_mcmc_quantiles(r_mcmc_path, "R")
    i_mcmc = _mean_mcmc_quantiles(i_mcmc_path, "I")

    print("building Swiss figures/tables ...")
    for target, cnn_samples, transformer_samples, flow_samples, simformer_samples, mcmc in (
        (
            "R", bayesflow.R, bayesflow_transformer.R,
            flow_matching.R, simformer.R, r_mcmc,
        ),
        (
            "I", bayesflow.I, bayesflow_transformer.I,
            flow_matching.I, simformer.I, i_mcmc,
        ),
    ):
        comparisons = (
            (
                "cnn_lstm_maf_vs_mcmc",
                [("BayesFlow", cnn_samples, COLORS["bayesflow"])],
                "CNN-LSTM + MAF versus MCMC",
            ),
            (
                "transformer_maf_vs_mcmc",
                [("BayesFlow Transformer", transformer_samples,
                  COLORS["bayesflow_transformer"])],
                "transformer + MAF versus MCMC",
            ),
            (
                "flow_matching_vs_mcmc",
                [("CFM", flow_samples,
                  COLORS["flow_matching"])],
                "direct conditional flow matching versus MCMC",
            ),
            (
                "simformer_vs_mcmc",
                [("Simformer-style", simformer_samples,
                  COLORS["simformer"])],
                "all-conditional flow matching versus MCMC",
            ),
            (
                "all_methods_vs_mcmc",
                [
                    ("BayesFlow", cnn_samples, COLORS["bayesflow"]),
                    ("BayesFlow Transformer", transformer_samples,
                     COLORS["bayesflow_transformer"]),
                    ("CFM", flow_samples,
                     COLORS["flow_matching"]),
                    ("Simformer-style", simformer_samples,
                     COLORS["simformer"]),
                ],
                "all methods and MCMC",
            ),
        )
        for stem, methods, title_suffix in comparisons:
            plot_swiss_methods_against_mcmc(
                target, methods, mcmc, figures / f"swiss_{target}_{stem}",
                title_suffix=title_suffix,
                low_band_opacity=stem == "all_methods_vs_mcmc",
            )
        plot_swiss_methods_against_mcmc(
            target,
            comparisons[-1][1],
            mcmc,
            figures / f"swiss_{target}_posterior_comparison",
            title_suffix="all methods and MCMC",
            low_band_opacity=True,
        )
    swiss_table = build_swiss_table(
        bayesflow, bayesflow_transformer, flow_matching, simformer,
        R_ref, I_ref, r_mcmc, i_mcmc,
    )
    _write_table(swiss_table, tables / "swiss_comparison")
    _write_table(
        build_main_swiss_table(swiss_table, runtime_run),
        tables / "swiss_comparison_main",
    )

    manifest = _mcmc_manifest(r_mcmc_path, i_mcmc_path)
    (output / "mcmc_quantile_manifest.json").write_text(json.dumps(manifest, indent=2))

    print("building European application figures ...")
    build_europe_figures(
        europe_run,
        figures / "europe",
        args.europe_legacy_band_level,
    )

    print("building simulated-data artifacts ...")
    indices = [int(x) for x in args.sim_indices.split(",") if x.strip()]
    plot_bayesflow_simulated(
        bayesflow_run, indices, figures / "bayesflow_simulated_recovery"
    )
    n_flow_cases = 2 if args.smoke else 4
    flow_truth_L, _, flow_samples_L, _ = _flow_matching_simulated_samples(
        flow_model,
        flow_matching_run,
        n_flow_cases,
        args.n_flow_post,
        flow_steps,
        args.seed + 91_000,
        cache / f"flow_simulated_{flow_matching_run.name}.npz",
    )
    plot_flow_matching_simulated(
        flow_truth_L,
        flow_samples_L,
        figures / "flow_matching_simulated_recovery",
    )
    simulated = build_simulated_table(
        bayesflow_run, bayesflow_transformer_run, flow_matching_run,
        simformer_train_run, sigma_run, phi_run, phi_sigma_run,
    )
    _write_table(simulated, tables / "simulated_comparison_all_runs")

    print("building inferred-sigma extension ...")
    sigma_cfg = _read_json(sigma_run / "config.json")
    fixed_cfg = _read_json(sigma_fixed_run / "config.json")
    plot_sigma_extension(
        fixed_sigma,
        inferred_sigma,
        r_mcmc,
        i_mcmc,
        float(sigma_cfg.get("sigma_lo", 0.03)),
        float(sigma_cfg.get("sigma_hi", 0.25)),
        float(fixed_cfg.get("sigma", 0.08)),
        figures / "inferred_sigma_extension",
    )
    sigma_table = build_sigma_table(
        fixed_sigma, inferred_sigma, sigma_fixed_run, sigma_run
    )
    _write_table(sigma_table, tables / "inferred_sigma_extension")

    print("building inferred-phi extensions ...")
    phi_cfg = _read_json(phi_run / "config.json")
    phi_sigma_cfg = _read_json(phi_sigma_run / "config.json")
    plot_ar1_hyperparameter_extension(
        fixed_ar1,
        inferred_phi,
        r_mcmc,
        i_mcmc,
        phi_cfg,
        figures / "inferred_phi_extension",
    )
    plot_ar1_hyperparameter_extension(
        fixed_ar1,
        inferred_phi_sigma,
        r_mcmc,
        i_mcmc,
        phi_sigma_cfg,
        figures / "inferred_phi_sigma_extension",
    )
    _write_table(
        build_ar1_hyperparameter_table(
            fixed_ar1,
            [(inferred_phi, phi_run), (inferred_phi_sigma, phi_sigma_run)],
        ),
        tables / "inferred_ar1_hyperparameters_extension",
    )

    print("building intervention artifacts ...")
    intervention = build_paired_intervention_table(
        intervention_run, flow_intervention_run
    )
    _write_table(intervention, tables / "intervention_summary")
    bayesflow_intervention = intervention[
        intervention["method"].eq("BayesFlow CNN-LSTM + MAF")
    ].copy()
    plot_intervention_design(bayesflow_intervention, figures / "intervention_design")
    plot_intervention_performance(
        bayesflow_intervention, figures / "intervention_performance"
    )
    build_intervention_trajectory_plots(
        intervention_run,
        bayesflow_run / "checkpoints" / "posterior.pkl",
        intervention,
        args.n_intervention_post,
        cache / "interventions",
        figures / "interventions",
    )
    _copy_figure_pair(
        figures / "interventions" / "intervention_O3",
        figures / "interventions" / "intervention_rapid_decrease",
    )
    build_flow_matching_intervention_plots(
        flow_model,
        flow_matching_run,
        intervention_run,
        args.n_flow_post,
        flow_steps,
        cache / f"flow_interventions_{flow_matching_run.name}",
        figures / "interventions",
    )

    integrate_supporting_evaluations(
        paired_run=paired_t100_run,
        length_run=length_sweep_run,
        ode_run=ode_sensitivity_run,
        figures=figures,
        tables=tables,
    )

    config = {
        **vars(args),
        "bayesflow_run": str(bayesflow_run),
        "bayesflow_transformer_run": str(bayesflow_transformer_run),
        "flow_matching_run": str(flow_matching_run),
        "flow_matching_steps": flow_steps,
        "simformer_train_run": str(simformer_train_run),
        "simformer_swiss_run": str(simformer_swiss_run),
        "sigma_run": str(sigma_run),
        "sigma_fixed_run": str(sigma_fixed_run),
        "phi_run": str(phi_run),
        "phi_sigma_run": str(phi_sigma_run),
        "intervention_run": str(intervention_run),
        "europe_run": str(europe_run),
        "flow_intervention_run": str(flow_intervention_run) if flow_intervention_run else None,
        "paired_t100_run": str(paired_t100_run) if paired_t100_run else None,
        "length_sweep_run": str(length_sweep_run) if length_sweep_run else None,
        "ode_sensitivity_run": str(ode_sensitivity_run) if ode_sensitivity_run else None,
        "runtime_run": str(runtime_run) if runtime_run else None,
        "latent_start": str(LATENT_START),
        "observed_start": str(OBSERVED_START),
        "reference_alignment": (
            "RI_true_poisson uses the repository's head-alignment convention; "
            f"I.true drops the first K_w={K_w} seed values"
        ),
        "mcmc_summary": (
            "pointwise mean of center/lower/upper after method == 'MCMC'; "
            "this is an averaged posterior summary, not pooled posterior draws"
        ),
        "posterior_band_quantiles": {
            "lower": POSTERIOR_LOWER_Q,
            "center": POSTERIOR_CENTER_Q,
            "upper": POSTERIOR_UPPER_Q,
            "central_coverage": POSTERIOR_COVERAGE,
            "applies_to": "all neural posterior bands and MCMC summaries",
        },
    }
    (output / "artifact_config.json").write_text(json.dumps(config, indent=2))
    print(f"done: {output}")


if __name__ == "__main__":
    main()
