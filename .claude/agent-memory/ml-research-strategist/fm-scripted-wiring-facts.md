---
name: fm-scripted-wiring-facts
description: Non-obvious signatures/shapes when wiring LIFlowMatchingPosterior into the scripted-R experiment
metadata:
  type: reference
---

Facts for wiring the flow-matching model into the scripted-break experiments (verify against code
before acting — signatures may have changed).

- `LIFlowMatchingPosterior.sample(D, n_samples, n_steps=50)` takes D FIRST, expects a single obs
  (D.shape[0] must be 1), returns `(L, I)` each `(n_samples, n_dyn)` with `n_dyn = valid_T + K_m - 1`.
  Contrast the OLD AR flow `LIFlow.sample(n_samples, D)` — argument order is REVERSED. The scripted
  helper `sample_posterior` in `scripts/_scripted_experiment_common.py` is written for LIFlow; a FM
  variant must swap arg order.
- Shapes line up automatically: scripted sim returns L,I of length 127 and D of length T=100;
  FM builds n_dyn = 100 + 27 = 127 internally. Good.
- `train_flow_matching_ou_li.py` saves checkpoint with `state_dict`, `method="li_flow_matching"`,
  and a `ctor` dict (d_model, n_heads, n_encoder_layers, n_vector_layers, dim_feedforward, dropout).
  So a loader can reconstruct `LIFlowMatchingPosterior(**ctor)` directly.
- FM is a rectified/linear-interpolant flow: `z_s=(1-s)z0 + s*theta_std`, target `theta_std - z0`,
  Euler-integrated over n_steps (default 50). theta = [L, log1p(I)] standardized by fitted
  `theta_mean/theta_std` buffers (fit on OU training data — keep frozen for OOD tests).
- `make_observed_R_curve` kinds today: piecewise, dieout (generic single step, up OR down),
  logistic_up/down/up_down. NO sharp transient pulse — that's the one new kind worth adding.
See [[intervention-spike-stress-test-design]].
