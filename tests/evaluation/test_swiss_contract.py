"""Reject the input and reference substitutions that invalidated the old Swiss comparison."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]

@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'experiments/04_swiss_application'))
    monkeypatch.delitem(sys.modules,'plot',raising=False)
    return runpy.run_path(str(ROOT/'experiments/04_swiss_application/run.py'))

def posterior_fixture(output,*,neural_detections=None):
    D=np.ones(100)
    np.savez(output/'swiss_observations.npz',D=D)
    (output/'posteriors').mkdir()
    np.savez(output/'posteriors/bayesflow_cnn_lstm.npz',L=np.zeros((4,127)),I=np.ones((4,127)),
             D=D if neural_detections is None else neural_detections,
             observation_start='2020-08-31',checkpoint_sha256='a'*64)

def test_rounding_is_shared_before_any_inference(recipe,tmp_path,monkeypatch):
    values=np.linspace(-.4,3.6,100)
    tensor=SimpleNamespace(numpy=lambda:values)
    globals=recipe['prepare'].__globals__
    monkeypatch.setitem(globals,'load_ch_window',lambda *args,**kwargs:tensor)
    monkeypatch.setitem(globals,'stl_smooth',lambda *args,**kwargs:(tensor,'STL'))
    recipe['prepare'](recipe['load_config'](),tmp_path)
    with np.load(tmp_path/'swiss_observations.npz') as stored:
        np.testing.assert_array_equal(stored['D'],np.rint(np.maximum(values,0)))
        np.testing.assert_array_equal(stored['raw'],values)

def test_swiss_summary_rejects_mismatched_neural_preprocessing(recipe,tmp_path):
    posterior_fixture(tmp_path,neural_detections=np.full(100,1.4))
    with pytest.raises(ValueError,match='mismatched Swiss neural input'):
        recipe['summarize'](recipe['load_config'](),tmp_path)

def test_swiss_summary_rejects_unqualified_and_simulated_reference(recipe,tmp_path):
    posterior_fixture(tmp_path)
    reference=tmp_path/'mcmc';reference.mkdir()
    for metadata in [{'passed':False,'dataset':'swiss_t100'}, {'passed':True,'dataset':'baseline_099'}]:
        (reference/'metadata.json').write_text(json.dumps(metadata))
        with pytest.raises(ValueError,match='dataset-specific and diagnostically qualified'):
            recipe['summarize'](recipe['load_config'](),tmp_path)


def test_fixed_swiss_report_windows_and_reference_status(tmp_path):
    report = runpy.run_path(str(ROOT / 'scripts/report_matched_swiss.py'))
    manifest = json.loads((ROOT / 'review_results/inputs/swiss/manifest.json').read_text())
    dates = report['swiss_dates'](manifest)
    quantiles = np.broadcast_to(np.arange(5)[:, None], (5, 127)).copy()
    quantiles[3:, -14:] += 5
    posterior = {'R': quantiles, 'I': quantiles}
    rows, daily = report['summarize']({'cfm': posterior}, dates)
    assert len(daily) == 254
    for target, expected in [('R', [99, 14, 85]), ('I', [127, 14, 113])]:
        regions = rows.loc[rows.target == target].set_index('region')
        assert regions.days.tolist() == expected
        assert regions.loc['final14', 'width90'] == 7
        assert regions.loc['preceding', 'width90'] == 2
    assert rows.rms_median_difference.isna().all()
    output = tmp_path / 'table.tex'
    report['write_table'](rows, output)
    assert 'Final 14 days' in output.read_text()
    assert 'RMS median difference' not in output.read_text()

    rows, _ = report['summarize']({'cfm': posterior, 'mcmc': posterior}, dates)
    np.testing.assert_allclose(rows.loc[rows.method == 'cfm', 'interval_iou90'], 1)
    report['write_table'](rows, output)
    assert 'RMS median difference' in output.read_text()
    assert '100.0' in output.read_text()
