---
name: scripted-ou-prewindow-mismatch
description: Scripted R sims pad the pre-observation latent window flat; OU training lets it fluctuate — a confound
metadata:
  type: project
---

Confound found while designing the scripted-break stress-tests (2026-07-08).

The latent L grid is N_DYN=127 = T(100) + K_m(28) - 1, of which the first K_m-1=27 days are
"pre-observation" (latent indices 0..26, days 1-K_m..-1).

- **OU training** (`sample_log_R_path(process="ou")` via `simulate_epidemic`) runs the OU process
  over the ENTIRE 127-day grid, so the pre-window fluctuates (stationary SD ~= sigma/sqrt(1-phi^2)
  ~= 0.08/sqrt(1-0.95^2) ~= 0.26 in log-R, i.e. R +-~29%).
- **Scripted path** (`simulator/scripted.py::extend_R_to_latent_grid`) pads the first 27 latent days
  with a CONSTANT R_obs[0]. So the scripted pre-window is exactly flat = itself mildly OOD vs OU.

**Why it matters:** a flat pre-window can make pre-window coverage/bias look artificially off and
contaminate break-aligned metrics if included.

**How to apply:** compute ALL headline break metrics in the OBSERVED window only
(latent slice `K_m-1 : K_m-1+T`) — this is already the convention in `_crossing_lag` and
`_recent_metrics` in `scripts/_scripted_experiment_common.py`. Report pre-window metrics separately,
never mixed into the intervention claim. Do not "fix" the standardizer being out-of-range on scripted
truth — that is part of the OOD effect, not a bug. See [[intervention-spike-stress-test-design]].
