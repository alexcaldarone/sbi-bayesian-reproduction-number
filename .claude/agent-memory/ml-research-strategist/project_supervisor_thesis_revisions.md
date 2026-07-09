---
name: project-supervisor-thesis-revisions
description: Supervisor's 6 thesis-revision directives (2026-07-09) and the strategic reframe of each
metadata:
  type: project
---

Supervisor gave 6 inputs to implement for the SBI-vs-MCMC reproduction-number thesis (2026-07-09):
1. Restructure results into one subsection per experiment TYPE: simulated vs real-world.
2. Add proper scores beyond KS/coverage: CRPS + log-score (CRPS already implemented in
   `evaluation/metrics.py::crps_per_day`; log-score + energy-score are NOT — new work).
3. Add VISUAL distributional overlap MCMC-posterior vs SBI-posterior (ribbons/KDEs, not point est).
4. Make AR(1) innovation variance sigma an INFERRED parameter (currently fixed sigma=0.08); put a
   prior on it and amortize.
5. Run BOTH MCMC and SBI on a WHOLE YEAR; supervisor thinks the flow can't handle sequences that long
   and asks about a sliding window.
6. Where to put flow matching (appendix vs main).

**Why (strategic reframe):**
- Item 5's premise ("flow can't do long sequences") is TRUE only for the old fixed-length SNPE
  (N_DYN=127). The variable-length FM (`LIFlowMatchingPosterior`) samples any T natively, so the
  question becomes empirical (does calibration/sharpness hold as T grows to a year), answerable by
  extending `eval_length_sweep_flow_matching.py`. Sliding-window is a FALLBACK + a compute-amortization
  argument, not the only path. See [[project-variable-length-requirement]].
- Item 6: flow matching should NOT be relegated to an appendix — it is the ENABLING method for the
  variable-length/whole-year results (item 5), which is a core thesis requirement. Recommend main-text
  Methods + main-text length/whole-year results, with FM implementation detail + a T=100 head-to-head
  control (FM matches MAF/NSF at the length SNPE can handle) in the appendix.
- Item 4 connects to the fixed-sigma real-data overconfidence finding (user auto-memory
  li-joint-real-data-overconfidence-sigma): amortizing sigma is the principled fix for hand-tuning it.

**How to apply:** When sequencing, treat item 1 (writing) + item 2 (metrics wiring) + obtaining MCMC
draws as unblockers to do first; length/whole-year on SIMULATED data (ground truth) as the decisive
P1; sliding-window + real whole-year + distributional overlap as P2; infer-sigma as P3. See
[[mcmc-reference-is-median-only]].
