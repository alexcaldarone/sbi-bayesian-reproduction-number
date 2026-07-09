# Memory index

- [Variable-length is a core thesis requirement](project_variable_length_requirement.md) — FM (L,I) model is the variable-length answer to fixed-length SNPE; user flagged this as very important
- [FM model positional encoding is the key length lever](reference_fm_positional_encoding.md) — dual signal (absolute sinusoidal PE + length-normalized time scalar); central to interpolation-vs-extrapolation ablation
- [evaluate() pools metrics across T](project_evaluate_pools_across_T.md) — current eval hides the length effect; must stratify by T for the length story
- [Intervention/spike stress-test design](intervention-spike-stress-test-design.md) — OOD break study for OU-prior FM posterior; train OU-only, test scripted breaks, broad-prior control
- [Scripted vs OU pre-window mismatch](scripted-ou-prewindow-mismatch.md) — scripted pads first K_m-1 latent days flat; OU fluctuates there. Confound: keep metrics in observed window
- [FM model + scripted-experiment wiring facts](fm-scripted-wiring-facts.md) — key signatures/shapes for LIFlowMatchingPosterior vs the AR-flow scripted experiment
- [Supervisor thesis-revision directives](project_supervisor_thesis_revisions.md) — the 6 inputs (2026-07-09) + strategic reframe (FM stays main-text; whole-year is empirical not impossible)
- [MCMC reference is median-only](mcmc-reference-is-median-only.md) — R_true_cache has no draws; distributional-overlap + whole-year comparison blocked on full MCMC samples
