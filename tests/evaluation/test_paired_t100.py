from collections import defaultdict

import numpy as np

from scripts.evaluate_paired_t100 import _aggregate, _case_metrics


def test_case_metrics_are_exact_for_degenerate_draws():
    truth = np.array([0.0, 1.0, 2.0])
    samples = np.repeat(truth[None, :], 8, axis=0)
    metrics = _case_metrics(truth, samples)
    assert np.allclose(metrics["squared_error"], 0.0)
    assert np.allclose(metrics["crps"], 0.0)
    assert np.all(metrics["coverage90"] == 1.0)
    assert np.all(metrics["width95"] == 0.0)


def test_aggregate_writes_one_row_per_model_and_channel():
    accumulator = defaultdict(lambda: defaultdict(list))
    truth = np.linspace(-1.0, 1.0, 127)
    rng = np.random.default_rng(4)
    for model in ("BayesFlow CNN-LSTM + MAF", "Direct conditional flow matching"):
        for channel in ("L", "R", "log1p_I"):
            samples = truth[None, :] + rng.normal(size=(20, 127))
            for key, value in _case_metrics(truth, samples).items():
                accumulator[(model, channel)][key].append(value)
    summary, daily = _aggregate(accumulator, n_post=20)
    assert len(summary) == 6
    assert set(summary["T"]) == {100}
    assert len(daily) == 6 * 127
    assert np.isfinite(summary["crps"]).all()
