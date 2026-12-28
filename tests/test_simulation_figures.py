"""Archived and fresh results should draw the same three simulation figures."""

import json
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg

from paper_figures import simulations

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
INPUTS = EXPERIMENTS / "inputs"


def _write_neural(folder, cases):
    folder.mkdir(parents=True, exist_ok=True)
    for label, name in (("bayesflow", "bayesflow_cnn_lstm"), ("flow_matching", "cfm")):
        curves = {}
        for target in cases[0]:
            bounds = np.stack([case[target][1][label] for case in cases])
            curves[target] = {
                "truth": [case[target][0].tolist() for case in cases],
                "lower": bounds[:, 0].tolist(),
                "median": bounds[:, 1].tolist(),
                "upper": bounds[:, 2].tolist(),
            }
        (folder / f"{name}.json").write_text(json.dumps({"curves": curves}))


def _write_reference(path, case):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for target, (_, curves) in case.items():
        frame = pd.DataFrame(curves["mcmc"].T, columns=simulations.QUANTILES)
        rows.append(frame.assign(index=frame.index, target=target))
    pd.concat(rows).to_csv(path, index=False)
    (path.parent / "completed.flag").touch()


def _recipe(n):
    return runpy.run_path(str(next(EXPERIMENTS.glob(f"{n:02d}_*/plot.py"))))


def test_numbered_recipes_match_archived_figures(tmp_path, monkeypatch):
    # Repackage the distributed examples as fresh evaluation JSON and R CSV.
    indices = [10, 60, 110, 160]
    cases = []
    with np.load(INPUTS / "examples.npz") as samples:
        for index in indices:
            key = f"index_{index:03d}"
            q = {m: samples[f"{key}_{m}"] for m in simulations.LABELS}
            case = {"R": (samples[f"{key}_truth"], q)}
            cases.append(case)
            _write_reference(tmp_path / f"examples/mcmc/{key}/quantiles_pooled.csv", case)
    _write_neural(tmp_path / "examples/evaluations", cases)
    data = pd.read_csv(INPUTS / "shift_examples.csv.gz")
    for setting, i in [("O3", 6), ("gamma_100", 0), ("gamma_10", 0)]:
        key = f"{setting}_{i:03d}"
        case = simulations._saved_example(data, key)
        _write_neural(tmp_path / "evaluations" / setting, [case] * (i + 1))
        _write_reference(tmp_path / f"mcmc/{key}/quantiles_all_retained.csv", case)

    images = {}

    def capture(fig, path, *, preserve_page_size):
        assert preserve_page_size
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        images[path] = np.asarray(canvas.buffer_rgba()).copy()
        return path

    monkeypatch.setattr(simulations, "save_pdf", capture)
    archive = tmp_path / "archive"
    with plt.rc_context():
        simulations.render(INPUTS, archive)
        _recipe(1)["render_paper_figure"]({"examples": {"indices": indices}}, tmp_path)
        config = {"evaluation": {"change_day": 50}, "simulator": {"observation_length": 100}}
        _recipe(2)["render_paper_figure"](config, tmp_path, np.load(INPUTS / "o3_mean.npy"))
        _recipe(3)["render_paper_figures"]({}, tmp_path)
    for saved, fresh in [
        ("baseline_examples.pdf", "simulated_recovery_all_methods.pdf"),
        ("rapid_intervention.pdf", "intervention_O3_method_comparison.pdf"),
        ("negative_binomial.pdf", "negative_binomial.pdf"),
    ]:
        np.testing.assert_array_equal(images[archive / saved], images[tmp_path / fresh])


def test_short_neural_preview_keeps_all_intervals_visible(tmp_path, monkeypatch):
    output = tmp_path / ".smoke"
    case = {}
    for target, level in (("I", 2500), ("R", 2)):
        truth = np.full(39, level)
        bounds = np.stack([truth * 0.8, truth, truth * 1.2])
        case[target] = truth, {"bayesflow": bounds, "flow_matching": bounds}
    for gamma in (100, 10):
        _write_neural(output / f"evaluations/gamma_{gamma}", [case])
    monkeypatch.setattr(simulations, "save_pdf", lambda fig, *a, **kw: fig)
    with plt.rc_context():
        (fig,) = _recipe(3)["render_paper_figures"]({}, output)
    for ax, upper in zip(fig.axes, (2.4, 3000, 2.4, 3000)):
        assert ax.get_xlim() == (-27, 11)
        assert ax.get_ylim()[1] >= upper
        assert [line.get_label() for line in ax.lines] == ["BayesFlow", "CFM", "Simulated truth"]
