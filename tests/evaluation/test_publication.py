"""Regression checks for the paper renderers, with small fixed arrays only."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from paper_figures import publication, simulations, swiss
from paper_metrics import swiss as swiss_data


@pytest.mark.parametrize("layout", ["default", "simulation", "swiss", "europe"])
def test_reference_is_grey_dashed_and_behind_estimates(layout):
    def line(method):
        return Line2D([], [], **publication.method_line_style(method, layout=layout))

    ref = line("mcmc")
    rgb = to_rgb(ref.get_color())
    assert max(rgb) - min(rgb) < 0.05
    assert ref.is_dashed()
    for method, color in [
        ("bayesflow", "#0072B2"),
        ("bayesflow_cnn_lstm", "#0072B2"),
        ("cfm", "#D55E00"),
        ("flow_matching", "#D55E00"),
        ("transformer", "#CC79A7"),
    ]:
        estimate = line(method)
        assert estimate.get_color() == color
        assert estimate.get_linestyle() == "-"
        assert estimate.get_linewidth() > ref.get_linewidth()
        assert estimate.get_zorder() > ref.get_zorder() > 1


def test_simulation_separates_truth_from_method_legend():
    truth = np.arange(127)
    bounds = np.stack((truth, truth + 1, truth + 2))
    fig, ax = plt.subplots()
    try:
        simulations.plot(ax, truth, {m: bounds for m in simulations.LABELS}, "I")
        publication.simulation_legend(fig, ax, height=0.95)
        assert ax.get_ylabel() == "Infections"
        assert ax.get_xlabel() == "Latent day"
        assert [[t.get_text() for t in legend.get_texts()] for legend in fig.legends] == [
            ["BayesFlow", "CFM", "MCMC"],
            ["Simulated truth"],
        ]
    finally:
        plt.close(fig)


def test_long_swiss_reference_is_behind_direct_and_rolling(tmp_path, monkeypatch):
    # Exercise the actual renderer. A local zorder override once undid the shared style.
    monkeypatch.setattr(swiss, "save_pdf", lambda fig, *a, **kw: fig)
    dates = pd.date_range("2020-08-03", "2021-07-03")
    neural = pd.DataFrame({"date": dates + pd.Timedelta(days=1)})
    reference = []
    for target, days in [("R", dates[28:]), ("I", dates)]:
        for i, quantile in enumerate(("q05", "q50", "q95")):
            neural[f"{target}_{quantile}"] = i
        reference.append(
            pd.DataFrame(
                {
                    "Date": days,
                    "quantity": target,
                    "tau": "tau=0.025",
                    "ql": 0.1,
                    "median": 1.1,
                    "qu": 2.1,
                }
            )
        )
    mcmc = tmp_path / "mcmc.csv"
    pd.concat(reference).to_csv(mcmc, index=False)
    for method in ("bayesflow", "cfm"):
        neural.to_csv(tmp_path / f"direct_{method}.csv", index=False)
        neural.to_csv(tmp_path / f"rolling_{method}.csv", index=False)

    with plt.rc_context():
        curves = swiss_data.long_series(tmp_path, mcmc)
        fig = swiss.long_period(curves, tmp_path / "figure.pdf")
        try:
            assert len(fig.axes) == 4
            for i, ax in enumerate(fig.axes):
                ref, direct, rolling = sorted(ax.lines, key=lambda line: line.get_zorder())
                assert ref.get_zorder() < direct.get_zorder() < rolling.get_zorder()
                assert [line.get_linestyle() for line in (ref, direct, rolling)] == ["--", "-", ":"]
                assert direct.get_color() == rolling.get_color()
                assert [band.get_hatch() for band in ax.collections] == [None, "///", None]
                expected = dates[28:] if i < 2 else dates
                for line in ax.lines:
                    np.testing.assert_array_equal(line.get_xdata(), expected)
                if i >= 2:
                    assert ax.get_xlabel() == "Date"
                    assert ax.get_ylabel() in ("Daily infections", "")
            assert [text.get_text() for text in fig.legends[0].get_texts()] == [
                "Direct BayesFlow",
                "Rolling BayesFlow",
                "Direct CFM",
                "Rolling CFM",
                "Sequential MCMC",
            ]
        finally:
            plt.close(fig)

    neural["date"] = dates
    neural.to_csv(tmp_path / "shifted.csv", index=False)
    with pytest.raises(ValueError, match="daily rows"):
        swiss_data._long_neural(tmp_path / "shifted.csv")


def test_european_archive_retains_reference_without_chain_directory(tmp_path, monkeypatch):
    from matplotlib.backends.backend_pdf import PdfPages

    path = tmp_path / "europe.npz"
    q = np.tile(np.array([0.6, 1, 1.4])[None, :, None], (1, 1, 127))
    data = dict(countries=["Austria"], bayesflow=q, cfm=q)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Missing European reference"):
        publication.european_panels(path, tmp_path, "2020-08-03", n_countries=1)
    np.savez(path, **data, mcmc=q)
    labels = []

    def capture(self, fig, **kwargs):
        np.testing.assert_allclose(fig.get_size_inches(), publication.PAPER_FIGSIZE)
        labels.extend(line.get_label() for line in fig.axes[0].lines)

    monkeypatch.setattr(PdfPages, "savefig", capture)
    with plt.rc_context():
        publication.european_panels(
            path, tmp_path, "2020-08-03", n_countries=1, require_reference=False
        )
    assert "MCMC" in labels
