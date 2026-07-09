---
name: project-evaluate-pools-across-t
description: train_flow_matching_ou_li.py evaluate()/summarize_metrics pool all metrics across T and across latent days, hiding the length effect
metadata:
  type: project
---

`evaluate()` and `summarize_metrics()` in `scripts/train_flow_matching_ou_li.py` compute SBC rank KS, coverage at (0.5,0.8,0.9,0.95), median RMSE, and mean 95% width — but `_concat()` pools every latent day of every test trajectory into one flat vector, regardless of T. It never stratifies by length, never tests T outside the training range, and T only appears as a `plot_examples` title.

**Why:** For the length story this pooling is a confound: shorter T has proportionally more prior-dominated left-edge days, so pooled calibration/width shifts with T even if per-day-position quality is identical. Metrics must be aligned by day-index-from-right-edge (nowcast horizon) and stratified into T bins.

**How to apply:** Length experiments need a stratified eval — carry per-trajectory T through `evaluate()`, bin by T, and report metrics per bin and per day-from-end. This is a minimal code delta, not a rewrite. Related: [[project-variable-length-requirement]], [[reference-fm-positional-encoding]].
