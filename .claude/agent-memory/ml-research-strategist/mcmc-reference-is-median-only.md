---
name: mcmc-reference-is-median-only
description: The cached MCMC reference is a median trajectory only, no posterior draws — blocks distributional-overlap and fair whole-year comparison
metadata:
  type: project
---

The MCMC reference the code uses (`data/raw/R_true_cache.json`, loaded by
`scripts/train_sbi_ou.py::load_R_true_reference`) contains ONLY `R.true` (a 90-day median
trajectory) + `mu.0_vec` + a `key` block (MCMC calib config: n.s_calib=20000, burn.in=1000,
K.w=12, K.m=28, window t.1=190..t.2=252 ~= 62 days). There are NO full posterior draws.
A `data/raw/R_true_cache.rds` exists and MAY hold draws — verify in R before relying on it.

**Why it matters:** Two supervisor items need the FULL MCMC posterior, not the median:
- Item 3 (visual distributional overlap MCMC vs SBI) needs MCMC draws/quantile bands per day.
- Item 5 (fair whole-year comparison) needs a whole-year MCMC RUN (the cache is only ~62-90 days),
  which does not exist yet — it is an expensive deliverable the supervisor/Kunsch code must produce.

**How to apply:** Before scheduling items 3 and 5, chase the supervisor for (a) full MCMC posterior
sample arrays over the Swiss window and (b) a fresh MCMC run over the full year. Until then those two
items are blocked; do item 1 (restructure), item 2 (metrics), and the simulated-data length study
(which needs no MCMC) first. A good null baseline for "SBI ~= MCMC": split MCMC draws in half and
compare SBI-vs-MCMC energy distance to MCMC-half-vs-MCMC-half. See
[[project-supervisor-thesis-revisions]].
