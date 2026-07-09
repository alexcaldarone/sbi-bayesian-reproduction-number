---
name: intervention-spike-stress-test-design
description: Experiment design for OOD structural-break (lockdown/spike) stress-tests of the OU-prior flow-matching posterior
metadata:
  type: project
---

Design memo (2026-07-08) for stress-testing `LIFlowMatchingPosterior` on scripted R breaks
(government-intervention drop, sudden spike, transient pulse). The model is trained OU-only
(`train_flow_matching_ou_li.py`, phi=0.95 sigma=0.08), so any sharp step is near-zero-probability
under the prior — the study is fundamentally an **OOD / prior-data-conflict failure-mode study**,
not a recovery test.

**Central design decision (the crux):**
- Default = Option (i): train OU-only, **freeze** the model, TEST on scripted breaks. Measures
  pure prior misspecification. Do NOT retrain per scenario (the OLD `experiment_scripted_r_recovery.py`
  wrongly trains on the scenario itself via `train_model`, conflating "learned the step" with "recovered it").
- Control = Option (iii): train ONE second model on a **broadened prior** (raise OU sigma to ~0.2-0.3,
  or Student-t innovations, or regime-switching/jump prior). This is what makes the lag decomposition
  real: `lag_prior = lag(OU) - lag(broad)`, shared residual = `lag_physical` (delay kernel + generation
  interval, unfixable). Without it the study is just "smooth prior smooths".
- Option (ii) (mix steps into training) = conditional follow-up only; it contaminates the OOD framing.

**Ranked hypotheses:** H1 prior rounds step into a ramp with signed transient bias (up after a drop,
down after a spike); H2 CI width inflates *locally* at the break (model self-signals unreliability —
a useful positive even if median biased); H3 detection lag = physical + prior, prior part fixable by
broadening; H4 down vs up asymmetry; H5 rounding worsens at low lam0/low gamma (prior dominates weak
likelihood); H6 lag shrinks with more post-break observed days (right-edge; shared with the
variable-length sibling investigation).

**Positive-result bar:** break-window 95% width >=1.3x baseline AND localized; signed-bias integral
over [c,c+14] has predicted sign at >=2 SE; lag_prior > 3 days; S1 drop 50%-attainment lag <= ~2 weeks.
**Negative:** width doesn't inflate AND break coverage < 0.5 (confidently wrong), or pulse peak
attenuation > 0.7 (spikes erased), or broadening doesn't shorten lag (all lag is physical).

Recommended first run: S1 drop (dieout pre=1.6 post=0.7 c=50), matched SNR, one frozen OU checkpoint,
produce signed-bias + width-inflation break-aligned profiles (tests H1+H2 at once) BEFORE building the
factorial or the broad-prior control. See [[scripted-ou-prewindow-mismatch]] and [[fm-scripted-wiring-facts]].
