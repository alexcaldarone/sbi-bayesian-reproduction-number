---
name: reference-fm-positional-encoding
description: The FM model carries two positional signals (absolute sinusoidal PE + length-normalized time scalar) — the key lever for length extrapolation
metadata:
  type: reference
---

In `LIFlowMatchingPosterior` (`flow_matching_li.py`) position is encoded TWICE, and the two disagree on how length is handled:

1. **Absolute-index sinusoidal PE** — `sinusoidal_position_encoding(t_max/n_max, d_model)` added to both D tokens (`encode_d`) and latent tokens (`vector_field`). Uses the raw integer index, NOT normalized by length.
2. **Length-normalized scalar feature** — in `encode_d`, `time = idx / (lengths-1)`; in `vector_field`, `latent_time = (latent_idx - (K_m-1)) / (d_lengths-1)`. This is normalized by sequence length, so the same absolute day maps to different values at different T.

**Why it matters:** The normalized scalar is what should help interpolation across the training range but is the prime suspect for hurting extrapolation to unseen T (an absolute day at T=180 lands at a normalized coordinate never seen in training). The absolute sinusoidal PE has the opposite failure mode (extrapolates positions unseen during training). This tension is the core mechanism for the PE ablation.

**How to apply:** The recommended PE ablation is length-normalized scalar vs absolute-day scalar (add a ctor flag on `LIFlowMatchingPosterior`). Latent grid: for observation length T, `N_DYN = T + K_m - 1`; the first `K_m-1 = 27` latent days precede the first observation (prior-dominated left edge), and the last ~`K_m` days are delay-censored (nowcast right edge). Related: [[project-variable-length-requirement]].
