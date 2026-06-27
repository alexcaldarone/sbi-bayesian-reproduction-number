# Evaluation framework

A config-driven way to compare trained models on identical data with identical metrics, and
produce paper-ready artifacts: a **leaderboard table**, **calibration diagnostics** (SBC ranks +
per-time coverage), **per-example recovery plots**, and a **statistical model comparison** (paired
bootstrap CIs + Wilcoxon).

The library lives in `src/sbi_bayesianreproductionnumber/evaluation/`; scripts are thin CLIs over
it.

## Concepts

| Piece | What it does |
|---|---|
| `posteriors.load_posterior(ckpt)` | Loads any model (`LIFlow`, `TransformerLIFlow`, `LTauFlow`, pickled `sbi`) into a uniform `PosteriorAdapter` with `.sample_paths_batch(D, n)`. |
| `datasets.from_simulated_dir(path)` | Wraps a frozen test set (the dir `simulate_dataset.py` writes). `datasets.real_ch()` builds the smoothed Swiss window + `R_true` reference. |
| `metrics` | The single source of truth: `point_summary`, `per_time_coverage`, `window_summary`, `sbc_ranks`/`sbc_rank_ks`, `crossing_lag`. |
| `runner.Evaluator` | Scores an adapter on a dataset → `EvalResult` (stable `summary` / `curves` / `per_example` + raw samples). |
| `compare.compare_results` | Paired bootstrap CI + Wilcoxon on the per-example metrics (valid because every model is scored on the *same* cases). |
| `plots.make_model_figures` | Standard per-model figures: recovery grids (L/R/I), per-time coverage, SBC rank histograms. |

The **standard views** are `L`, `R = exp(L)`, `I`, `log1p_I`, and `tau2`; each is evaluated only
when the model produces it *and* the dataset has ground truth for it.

## Workflow

1. **Freeze a held-out test set** from the *same* simulation config as training, with a different
   seed (so train and test are disjoint draws of the same distribution):

   ```bash
   python scripts/simulate_dataset.py --config configs/simulation/li_ou.yaml \
       --seed 999 --out-dir data/simulated/li_ou_test
   ```

2. **Train each model** (e.g. `scripts/train_li.py`) and note its checkpoint path.

3. **Compare** — edit `configs/evaluation/li_compare.yaml` to list your models, then:

   ```bash
   python scripts/evaluate.py --config configs/evaluation/li_compare.yaml
   ```

   This writes one run dir containing, per model, `metrics.json` / `summary.csv` /
   `coverage_per_time.csv` / `posterior_test_raw.npz` / `plots/*.png`, plus run-level
   `leaderboard.csv`, `model_comparison.csv`, and `eval_config.json`.

4. **Aggregate** across runs/scenarios into one table for the paper:

   ```bash
   python -m scripts.aggregate_results results/2026-* --out results/leaderboard.csv
   ```

For a quick ad-hoc comparison without a config:

```bash
python scripts/compare_models.py --dataset-path data/simulated/li_ou_test \
    --model li_flow=results/<run>/checkpoints/li_flow.pt \
    --model transformer=results/<run>/checkpoints/li_transformer_flow.pt
```

## Adding things

- **A new model:** make `load_posterior` recognise its checkpoint (it already sniffs `LIFlow` /
  `LTauFlow` and dispatches `method` strings via the flow factory). No metric/plot changes needed.
- **A new metric:** add it to `metrics.py` and reference it from `Evaluator.run` (summary metrics
  return a flat dict; curve metrics return per-time arrays). Calibration diagnostics like TARP /
  SBC-ECDF slot in here.
- **A new scenario:** generate another frozen dataset and point a new eval config at it.

## Notes

- Run the tests with `.venv/bin/python -m pytest tests/evaluation/` (on macOS `uv run` fails on
  CUDA wheels).
- Existing study scripts (`sbc_LI_embedded.py`, …) are thin wrappers: they simulate + train, then
  delegate metrics/figures/saving to `Evaluator` + `make_model_figures`.
