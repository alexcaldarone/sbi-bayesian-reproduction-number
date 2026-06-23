# Research roadmap — amortized SBI for the time-varying reproduction number

## Context

Amortized SBI for the time-varying reproduction number `R_t`, BayesFlow-style (Radev et al.
2020, arXiv:2003.06281): `sbi` (SNPE/SNLE/SNRE) + `lampe`, a learned `EpidemicEmbedding`
(Inception-1D CNN + BiLSTM → 64-d) feeding a MAF, plus custom autoregressive Gaussian flows
(`AutoRegressiveLFlow`, `AutoRegressiveLTauFlow`) over the latent log-`R` path. Generative
model = discrete renewal equation with infections `I_t ~ Poisson/NegBin(R_t·Σ_k w_k I_{t-k})`
and detections `D_t` via an incubation⊗reporting delay kernel. Targets today: `(τ, log R0)`
and the log-`R` path `L`; `I` is simulated but not inferred. Recent win: stationary AR(1)/OU
prior on `L` fixing random-walk degeneration. Validation: SBC + multi-level coverage on Swiss
`COVID19Cases_geoRegion` data vs. an MCMC-calibrated `R_true_cache`.

**Decisions:** staged (workshop short-paper → JRSS-C/AOAS journal); ~2–3 month focused core;
core = infer `I_t` (+ nowcast/forecast) and multi-country validation; calibration/UQ as
core-supporting; transformers/Simformer + theory as stretch. Two framings to judge.

## Positioning — two framings to judge
- **A — Balanced (method + multi-country data):** *a calibrated, misspecification-aware
  amortized method that jointly recovers `R_t` and incidence `I_t` and transfers across
  countries.* Hooks: renewal-consistency posterior (N1) and/or GI-marginalized inference
  (N2) + conformal calibration + MMD misspecification flag. Fit: JRSS-C.
- **B — Applied case study:** *first systematic, calibrated amortized estimation of `R_t`
  and incidence across countries, benchmarked vs. EpiEstim (Cori et al. 2013) and EpiNow2
  (Abbott et al. 2020), with honest OOD/misspecification diagnostics.* Method = engineering.
  Fit: AOAS / JRSS-C applied.
- Recommendation: lean A for the workshop, let the journal flex toward B once multi-country
  + calibration results are in. Both reachable from the same core.

## Staged deliverables
- **Workshop (≈6–8 wks):** "Calibrated, misspecification-aware amortized inference of `R_t`
  *and* incidence, validated across countries." = W1 + W3 core + one hook (N1 or N2) + 2–3
  countries (W2).
- **Journal build-out:** full multi-country, full misspecification battery, gold-standard
  benchmarking, one stretch item (S1 or S2).

## CORE workstreams (~2–3 months)
- **W1 — infer the infection curve `I_t` (+ nowcast/forecast).** Add `I[K_w:]` (aligned with
  `L`) as a joint per-step target on the autoregressive flow. Nowcast = condition on
  right-truncated `D`; forecast = sample the OU prior forward through the renewal model.
  Refs: Goldstein et al. 2009 (PNAS deconvolution); Höhle & an der Heiden 2014; McGough et
  al. 2020 (NobBS); Abbott et al. 2020 (EpiNow2); Flaxman et al. 2020. **[In progress on
  branch `feat/I-estimation`.]**
- **W2 — multi-country external validation (a genuine OOD test).** The Swiss-trained
  amortizer applied elsewhere is an honest misspecification experiment. Generalize the
  region-aware loader (`data.load_ch_window`/`compute_lam0_seed`/`stl_smooth`) to OWID-format
  `(region, date, count)` (Mathieu et al. 2021). Pick countries with public gold-standard
  `R_t` (Germany/RKI, England/UKHSA, Italy, Austria, US states) and benchmark vs. EpiEstim
  (`epyestim`) and EpiNow2. Per-country misspecification flag (W3c). Kernels (`kernels.py`)
  configurable per country; also run the fixed-kernel OOD study.
- **W3 — calibration, UQ, misspecification (core-supporting; workshop backbone).**
  (a) Coverage beyond marginal SBC: **TARP** (Lemos et al. 2023, arXiv:2302.03026) +
  SBC-ECDF with simultaneous bands (Säilynoja/Bürkner/Vehtari 2022). (b) **Conformal**
  credible bands: CANVI (Patel et al. 2023), CP4SBI (2025, arXiv:2508.17077), balanced NPE
  (Delaunoy et al. 2022/2023), calibration regularization (Falkiewicz et al. 2024). (c)
  **Misspecification detection**: MMD in the learned summary space (Schmitt et al. 2023/2024,
  arXiv:2112.08866 / 2406.03154). (d) Robustification (stretch): RNPE (Ward et al. 2022,
  arXiv:2210.06564), robust SNL (Kelly et al. 2024, arXiv:2301.13368), or flow-matching
  calibration (arXiv:2509.23385).

## Problem-specific misspecification battery
M1 generation-interval misspecification (highest priority; `R_t` very sensitive — Gostic et
al. 2020, Park et al. 2021; motivates N2); M2 time-varying/wrong reporting delays +
right-truncation; M3 day-of-week/holiday/batch-reporting artifacts (motivates N4); M4
time-varying ascertainment/under-reporting; M5 heavy tails/super-spreading
(contaminated/zero-inflated); M6 structural (age-structured/spatial/SEIR with matched `R_t`);
M7 seeding (`lam0_seed`). Report bias/coverage degradation *and* whether the W3c MMD detector
flags each (detectable vs. silent failures is itself a result). Poisson↔NegBin already
supported and likely benign.

## STRETCH tier
- **S1 — transformers / score-based (re: arXiv:2404.09636).** (i) Transformer/Set-Transformer
  summary net as an ablation (Vaswani et al. 2017; Lee et al. 2019; JANA/BayesFlow, Radev et
  al. 2023). (ii) Flow-matching (FMPE, Wildberger et al. 2023, arXiv:2305.17161) or score
  estimation (Sharrock et al.; Geffner et al. 2023) posterior — fixes the rigid per-step
  Gaussian of the current AR flow and scales to the 127+ dim trajectory. (iii) **Simformer**
  all-in-one (Gloeckler et al. 2024, ICML, arXiv:2404.09636): tokenize `(params, R path, I
  path, D, kernels)`, transformer + score diffusion over the joint with attention masks =
  renewal dependency. Buys arbitrary conditioning (posterior/likelihood, nowcast, forecast,
  joint kernel inference), function-valued `R_t(t)` via Fourier features, missing/irregular
  data, interval conditioning (seroprevalence bounds). Their own example is SIRD with
  function-valued `β(t)` — almost this problem. Caveats: slower SDE sampling; masks don't
  guarantee conditional independence.
- **S2 — novel methodological/theoretical.** **N1** renewal-consistency-constrained posterior
  (build `λ_t = R_t Σ_k w_k I_{t-k}` into the joint `(R,I)` flow; Weilbach et al. 2023). **N2**
  marginalize nuisance kernels (priors over GI/delay params, amortize → `R_t` posterior
  marginalizes GI uncertainty; turns the field's biggest weakness into principled
  marginalization). **N3** calibration-regularized / self-consistent training. **N4**
  surveillance-aware robust amortizer (RNPE-style error model for weekly/batch/ascertainment
  artifacts). **N5** online amortized `R_t` with MMD drift/early-warning alarm. **N6**
  identifiability/contraction theory for the ill-posed deconvolution (AOAS/JRSS depth).
  Strongest & most feasible: **N1, N2**.

## Key references
Radev et al. 2020 (arXiv:2003.06281); Radev et al. 2021 (OutbreakFlow, PLoS Comput Biol
17(10):e1009472); Gloeckler et al. 2024 (Simformer, ICML, arXiv:2404.09636); Wildberger et
al. 2023 (FMPE, arXiv:2305.17161); Lemos et al. 2023 (TARP, arXiv:2302.03026);
Säilynoja/Bürkner/Vehtari 2022; Talts et al. 2018 (arXiv:1804.06788); Schmitt et al.
2023/2024 (arXiv:2112.08866 / 2406.03154); Ward et al. 2022 (arXiv:2210.06564); Kelly et al.
2024 (arXiv:2301.13368); Patel et al. 2023 (CANVI); CP4SBI 2025 (arXiv:2508.17077); Cori et
al. 2013 (EpiEstim); Fraser 2007; Gostic et al. 2020 (PLoS Comput Biol 16(12):e1008409);
Abbott et al. 2020 (EpiNow2); Flaxman et al. 2020 (Nature); Goldstein et al. 2009 (PNAS);
Park et al. 2021; Mathieu et al. 2021 (OWID); Vaswani et al. 2017; Lee et al. 2019 (Set
Transformer); Weilbach et al. 2023.
