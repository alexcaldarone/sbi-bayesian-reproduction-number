# Why the naive (random-walk) simulator degenerates — model summary and proof

This note records (a) a self-contained mathematical summary of the Künsch & Sigrist renewal
model and the amortized SBI setup, and (b) a rigorous proof that the random-walk prior on
`L = log R` makes simulated trajectories degenerate to 0 or ∞, motivating a stationary prior
on `L` as an alternative to grounding simulations in real data.

Cross-references to code: the random walk lives at
`src/sbi_bayesianreproductionnumber/simulator/epidemic.py:52-56`; the integrated-RW standard
deviation `τ·sqrt(T(T+1)(2T+1)/6)` derived below is already computed empirically in
`scripts/real_data_based_epidemic_ou.py:129`; the data-grounded baseline this proof argues
against is `scripts/real_data_based_epidemic_ou.py:51` (`L = L_true + lfilter(...)`).

---

## 1. The generative model (Künsch & Sigrist renewal model)

Let `I_t ≥ 0` be new infections on day `t = 1,…,T`, and `R_t > 0` the effective reproduction
number, with `L_t := log R_t`. The naive latent dynamics are a Gaussian random walk:

    L_0 = log R_0,   L_t = L_{t-1} + ε_t,   ε_t ~ N(0, τ²)   (iid),         (RW)

so `L_t = L_0 + Σ_{j≤t} ε_j`. Infections follow the discrete renewal equation with a fixed
generation-interval kernel `w = (w_1,…,w_{K_w})`, `w_k ≥ 0`, `Σ_k w_k = 1`:

    λ_t = R_t Σ_{k=1}^{K_w} w_k I_{t-k},    I_t | (I_{t-1},…) ~ Poisson(λ_t).   (model-I)

(The negative-binomial variant replaces `Poisson(λ_t)` by a Gamma–Poisson mixture with
overdispersion `γ`; it does not affect the argument.) Seeding: `I_{1-K_w},…,I_0 ~ Poisson(λ⁰)`.

Observation with reporting delays uses a delay kernel `m`: each infection is detected after a
random delay, `(A_{s,·}) | I_s ~ Multinomial(I_s; m_1,…,m_{K_m}, m_+)`, and the observed case
counts are `D_t = Σ_{k=1}^{K_m} A_{t-k, t}`.

Observed data: `D_{1:T}`. Latent variables: `θ = (L_{1:T}, I_{1:T}, τ, …)`. The reference
inference (Künsch & Sigrist) is a bespoke MCMC over `p(θ | D_{1:T})`.

## 2. The amortized SBI setup (BayesFlow-style)

Two networks are trained jointly: a summary network `h_ψ : D_{1:T} ↦ s ∈ R^d` (an Inception
1-D CNN + BiLSTM), and a conditional normalizing flow `q_φ(θ | s)`. Training maximizes the
expected conditional log-density over the **prior predictive**:

    (φ̂, ψ̂) = argmax  E_{θ~p(θ)} E_{D~p(D|θ)} [ log q_φ(θ | h_ψ(D)) ].          (SBI)

The Monte-Carlo estimator draws `θ⁽ⁱ⁾ ~ p(θ)`, simulates `D⁽ⁱ⁾ ~ p(D|θ⁽ⁱ⁾)` via (RW)–(obs),
and averages. The networks only ever see training pairs from the prior predictive
`p(D) = ∫ p(D|θ) p(θ) dθ`; if `p(D)` is supported on degenerate data, inference fails.

---

## 3. Degeneration of the naive simulator — statement and proof

### Step 1 — Deterministic growth engine (Künsch & Sigrist, Lemma 1)

For a **constant** `R`, taking expectations of (model-I) gives the linear recursion
`ψ_t = R Σ_k w_k ψ_{t-k}` for `ψ_t = E(I_t)`. In companion-matrix form `ψ_t = A ψ_{t-1}`, with
characteristic polynomial `P(λ) = λ^{K_w} − R Σ_k w_k λ^{K_w−k}`. Since
`P(λ)λ^{−K_w} = 1 − R Σ_k w_k λ^{−k}` rises monotonically from `−∞` to `1` as `λ: 0 → ∞`, there
is a **unique positive (Perron) root** `ρ`, and every other eigenvalue is strictly smaller in
modulus. Lemma 1 concludes:

- **Part 1 (mean):** `E(I_t) ρ^{−t} →` positive constant, i.e. `E(I_t) ~ c ρ^t`; equivalently
  `log E(I_t) = t log ρ + O(1)`. Here `ρ` solves the **Euler–Lotka** equation
  `1 = R Σ_k w_k ρ^{−k}`.
- **Part 2 (fluctuations, R > 1):** `Cov(I_t, I_{t−j}) ρ^{j−2t} →` constant, so the coefficient
  of variation stays bounded — the trajectory tracks its exponential mean up to an `O(1)` ratio.

Define the per-step log-growth rate `r(R) := log ρ(R)`. From Lemma 1 it is strictly increasing
with **sign(r(R)) = sign(R − 1)** (since at `λ=1` the polynomial value is `1 − R`), and
differentiating Euler–Lotka at `(R,ρ)=(1,1)` gives `r'(1) = 1/w̄` with `w̄ = Σ_k k w_k` (mean
generation interval). Part 2 makes the "neglect demographic noise in the growing regime"
rigorous: `log I_t = log E(I_t) + O_p(1)`.

### Step 2 — Accumulation under a time-varying path (Assumption A1)

When `R_t` varies slowly relative to the relaxation of sub-dominant modes, the leading
log-growth of `ψ_t = A_t ψ_{t−1}` is the sum of instantaneous Perron rates:

    log E(I_t | L_{1:t}) = Λ_t + O(1),    Λ_t := Σ_{s=1}^{t} r(R_s) = Σ_{s=1}^{t} r(e^{L_s}).   (A1)

This is the only approximation; it is exact in the frozen-`R` limit. Rigorously, `Λ_t` is the
top Lyapunov exponent of the product `Π_s A_s`, and A1 asserts it is well approximated by the
integrated quenched rate (a Furstenberg-type statement).

### Step 3 — Reduce to an integrated random walk

Near criticality `r(e^L) ≈ L/w̄`, so `Λ_t ≈ U_t / w̄` with `U_t := Σ_{s=1}^t L_s`. Under (RW),
`L_s = L_0 + Σ_{j≤s} ε_j`, hence `U_t = t L_0 + Σ_{j=1}^t (t−j+1) ε_j` is exactly Gaussian:

    E[U_t] = t L_0,    Var(U_t) = τ² Σ_{m=1}^t m² = τ² t(t+1)(2t+1)/6 = (τ² t³/3)(1 + o(1)).   (3.3)

The variance is **super-diffusive (∝ t³)** — the signature of an *integrated* random walk: the
walk `L_s` is already non-stationary (`Var(L_s) = s τ²`), and integrating once more gives `t³`.

### Step 4 — Anti-concentration: realistic trajectories are rare

Call a trajectory *realistic at the horizon* if `I_T ∈ [m, M]`, `0 < m < M < ∞`. By (A1) and
Step 3 this is `U_T ∈ B`, a **fixed** interval of width `W = w̄ log(M/m)`, independent of `T`.
Since `U_T` is Gaussian, its density is bounded by `(√(2π)·sd(U_T))⁻¹`, so the mass in any
width-`W` interval obeys

    Pr(I_T ∈ [m,M]) = Pr(U_T ∈ B) ≤ W / (√(2π)·sd(U_T))
                    = √3·W / (√(2π)·τ·T^{3/2}) = O(T^{−3/2}) → 0.                  (3.4)

With `L_0 = 0` the complementary mass splits evenly between the two absorbing extremes:
`Pr(I_T → ∞), Pr(I_T → 0) → 1/2`.

### Step 5 — Extinction is genuinely absorbing

On the sub-critical branch (`U_T → −∞`, i.e. `Π_s R_s = e^{U_T} → 0`), once `λ_t` is small,
`Pr(I_t = 0) = e^{−λ_t}` is bounded away from 0, and `I_t = 0 ⇒ I_{t'} = 0 ∀ t' > t`: the
**subcritical Galton–Watson** branch dies in finite time a.s. The super-critical branch grows
geometrically (Lemma 1, Part 1) until it overflows the numerical ceiling
(`LAM_NUMERIC_CAP = 1e7`). Lemma 1 governs which branch is taken; the branching mechanism makes
both terminal.

### Step 6 — Consequence for SBI and the remedy

By (3.4)–(3.5) the prior predictive `p(D)` concentrates, with mass `1 − O(T^{−3/2})`, on
degenerate (all-zero or overflowing) datasets. On such data `h_ψ(D)` is uninformative about
`L_{1:T}`, so (SBI) receives negligible gradient on the `O(T^{−3/2})`-measure set of realistic
trajectories. The defect is the `t³` integrated-variance scaling of a **non-stationary** prior.
Two remedies attack the exponent:

1. **Real-data grounding** pins `L_t = L_t^{true}(+ small noise)`, so `Var(U_T) → 0` and (3.4)
   is vacuous — but it ties the simulator to one observed epidemic and defeats amortization.
2. **A stationary, mean-reverting prior** (OU/AR(1) `L_t = μ + φ(L_{t-1}−μ) + ε_t`, `|φ|<1`;
   or a stationary GP) keeps `Var(L_t)` bounded, so the integrated path is only *diffusive*,
   `Var(U_T) = O(T)` rather than `τ²T³/3`. At the finite horizons of interest (`T ~ 10²`) the
   standard deviation can be tuned **below** the band width `W`, giving an `O(1)` yield of
   realistic trajectories **without any real-data anchoring**, while still permitting genuine
   time-variation in `R_t`. The mean reversion is what prevents the path from committing to a
   sustained super-/sub-critical regime — the sole driver of degeneration. ∎

---

## 4. Paper-ready paragraph

> Künsch and Sigrist's Lemma 1 shows that for a constant reproduction number `R` the expected
> incidence grows geometrically, `E(I_t) ~ c ρ(R)^t`, where `ρ(R)` is the Perron root of the
> Euler–Lotka equation `1 = R Σ_k w_k ρ^{−k}`; hence the per-step log-growth rate
> `r(R) = log ρ(R)` is strictly increasing with `sign r(R) = sign(R−1)` and `r'(1) = 1/w̄`, and
> (their Part 2) the trajectory tracks this trend up to bounded relative fluctuations. Under the
> random-walk prior `L_t = log R_t = L_{t−1} + ε_t`, `ε_t ~ N(0, τ²)`, accumulating the
> instantaneous rates gives `log I_t ≈ Σ_{s≤t} r(R_s) ≈ U_t/w̄` with `U_t = Σ_{s≤t} L_s`. But
> `U_t` is an integrated random walk, `Var(U_t) = τ² t(t+1)(2t+1)/6 ~ τ² t³/3` — super-diffusive.
> By Gaussian anti-concentration the probability that final incidence remains in any fixed
> realistic band `[m, M]` is at most `√3·w̄ log(M/m) / (√(2π)·τ T^{3/2}) = O(T^{−3/2}) → 0`, the
> complementary mass splitting between super-exponential explosion and almost-sure extinction at
> the absorbing state `I = 0` (the subcritical/supercritical Galton–Watson dichotomy). Lemma 1
> thus supplies the deterministic growth law, but the degeneration is a property of the
> stochastic, non-stationary prior: the prior predictive concentrates on uninformative data and
> the amortized SBI objective is starved of signal on realistic trajectories. The defect is the
> `t³` integrated-variance scaling; it vanishes under data grounding (`Var U_T → 0`) or,
> retaining amortization, under a stationary mean-reverting prior (OU/GP) for which
> `Var U_T = O(T)` and can be kept below the realistic-band width at the finite horizons of
> interest.

---

**Footnote (rigor hardening).** Step 1 is exact (Künsch & Sigrist, Lemma 1). The only
approximation is Assumption A1 (Step 2): the adiabatic accumulation `Λ_t = Σ_s r(R_s)`. For a
fully rigorous treatment, define `Λ_t` as the top Lyapunov exponent of the random matrix product
`Π_s A_s` and invoke a Furstenberg/Oseledets bound; the qualitative two-absorbing-state
conclusion needs only that `r` is continuous, strictly increasing and sign-preserving (Lemma 1),
not the linearization `r(L) ≈ L/w̄`, which is used solely to obtain the clean `τ²T³/3` constant.
For the stationary AR(1) remedy, `Var(U_T) = 1ᵀ C 1` with `C_{ij} = σ²/(1−φ²)·φ^{|i−j|}`, which
is `Θ(T)` (long-run variance `σ²/(1−φ)²` per unit time).
