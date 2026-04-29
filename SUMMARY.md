# SVI-SBI Notebook: Detailed Summary

## 1. Overview — The SVI-SBI Framework

The notebook implements a hybrid inference framework that combines **Simulation-Based Inference (SBI)** for low-dimensional parameters θ and **Structured Variational Inference (SVI)** for high-dimensional latent paths z.

**Factorized posterior:**
```
q(θ, z | y) = q_SBI(θ | y) · q_SVI(z | y, θ)
```

- `q_SBI(θ | y)`: amortized posterior over low-dimensional parameters θ, trained via Neural Posterior Estimation (NPE / SNPE) using the `sbi` library.
- `q_SVI(z | y, θ)`: recognition network that maps observed data and parameters to a variational distribution over the latent path z, trained by maximizing the ELBO.

The two components are trained independently and then composed at inference time: NPE first infers a distribution over θ given the observed data, then the recognition network infers z conditioned on each sampled θ. This decomposition is exact under the factorized posterior approximation.

Two test cases are implemented: a Poisson state space model (Block B) and a self-exciting epidemic count process (Block C), sharing the same infrastructure (Block A) and diagnostics (Block D).

---

## 2. Block A — Shared Infrastructure (cells A1–A3)

### 2.1 Probabilistic Helpers (cell A2)

**`poisson_log_prob_continuous(x, lam)`**

Standard Poisson log-probability extended to continuous (non-integer) arguments via the `lgamma` function:
```
log p(x; λ) = x·log(λ) − λ − log Γ(x+1)
```
This coincides with the standard formula for integer x. For real-valued x > 0 it provides a smooth, differentiable surrogate — which is necessary because the latent variable z (the infection count) is sampled from a continuous LogNormal distribution during training. The function is verified against `torch.distributions.Poisson` for integer inputs.

**`log_q_lognormal(log_z, mu, log_sigma)`**

Log-density of the LogNormal(μ, σ²) distribution evaluated at z = exp(log_z):
```
log q(z) = −log_z − log(σ) − ½ log(2π) − ½ ((log_z − μ)/σ)²
```
This is the entropy term in the ELBO. Note the explicit Jacobian term `−log_z` arising from the change of variables z → log_z.

### 2.2 Variational Family (cell A3)

**Assumption:** The variational posterior over the latent path is factorized across time steps:
```
q(z | y, θ) = Π_{t=1}^{T}  LogNormal(μ_t(y, θ), σ_t(y, θ)²)
```
This is a **mean-field** approximation: the variational family ignores correlations between latent states at different times. The LogNormal family is chosen because:
1. z_t are non-negative count-valued latents (z_t ≥ 0 supported).
2. LogNormal enables the **reparameterization trick**: z_t = exp(μ_t + σ_t · ε_t), ε_t ~ N(0,1), making gradient estimation low-variance.
3. It provides a smooth continuous relaxation of discrete count distributions.

The parameters (μ_t, σ_t) are output by a **recognition network** that conditions on the full observed sequence y and the parameters θ.

### 2.3 Recognition Network Architecture (cell A3 — `RecognitionNet`)

```
Input:  [log1p(y_t), θ]   at each time step t   — shape (B, T, 1+D_theta)
GRU:    hidden_dim=64, 1 layer, unidirectional    — shape (B, T, 64)
Head:   Linear(64→64) → Tanh → Linear(64→2)      — shape (B, T, 2)
Output: (μ_t, log σ_t)  clamped to [-4.0, 0.5]
```

**Notes:**
- The GRU is named `self.bigru` in the code but is initialized with `bidirectional=False` — it is unidirectional. This means the hidden state at time t only sees observations y_1, ..., y_t, missing information from future time steps.
- Observations are log-transformed (`log1p(y_t)`) before input to compress the dynamic range of count data.
- The parameters θ are broadcast across all time steps and concatenated with y at each step, allowing the network to condition its path estimate on the inferred parameters.
- `log_sigma` is hard-clamped: `log_sigma_min=-4.0` (σ_min ≈ 0.018) and `log_sigma_max=0.5` (σ_max ≈ 1.65). The upper clamp prevents runaway variance that causes catastrophic ELBO values.

### 2.4 ELBO and Training (cell A3)

**`compute_elbo`:**
```
ELBO = E_{q(z|y,θ)}[ log p(y|z,θ) + log p(z|θ) − log q(z|y,θ) ]
```
Implemented with the reparameterization trick. `n_mc=1` Monte Carlo sample is used per forward pass — this is sufficient because each sequence of length T provides T terms in the sum, giving low variance estimates.

**`train_recognition_net`:**
- **Optimizer:** Adam
- **LR Scheduler:** `CosineAnnealingLR(T_max=n_epochs)` — cosine decay from the initial learning rate to 0
- **Gradient clipping:** `clip_grad_norm_(..., max_norm=1.0)` — essential for numerical stability when latent rates are large (epidemic model)
- **Mini-batch SGD:** random permutation per epoch, batch_size configurable

### 2.5 Joint Inference (cell A3 — `joint_inference`)

At test time, the two trained components are composed:
1. Sample N=500 parameters θ_i from the NPE posterior: `θ_i ~ q_SBI(θ | y_obs)`
2. For each θ_i, run the recognition network to get `(μ_t^i, σ_t^i)` — the variational parameters for the latent path conditional on that θ_i
3. Compute the **marginal** credible interval by drawing `n_z_per_theta=20` samples from each conditional LogNormal and taking quantiles over all N×20 samples:

```python
eps   = randn(N, n_z_per_theta, T)
z_all = exp(mu.unsqueeze(1) + sigma.unsqueeze(1) * eps)   # (N, 20, T)
z_flat = z_all.reshape(-1, T)                              # (N*20, T)
z_lower = quantile(z_flat, 0.05, dim=0)
z_upper = quantile(z_flat, 0.95, dim=0)
```

This gives the correct marginal posterior CI for z_t. An incorrect (but common) alternative is to average per-θ conditional quantiles, which underestimates uncertainty.

---

## 3. Block B — Test Case 1: Poisson SSM (cells B1–B6)

### 3.1 Model

```
θ = (ρ, q, log λ₀)    prior: BoxUniform([0, 0.05, -2], [0.95, 1.5, 2])
log(z_0) ~ Normal(log λ₀, q²)
log(z_t) | log(z_{t-1}) ~ Normal(ρ · log(z_{t-1}), q²)    [AR(1) on log-scale]
y_t | z_t ~ Poisson(z_t)
```

This is a log-scale autoregressive state space model. The latent state z_t represents the (unobserved) Poisson rate at time t.

### 3.2 Log-Prob Functions (cell B3)

**`log_pz_ssm(z, log_z, theta)`** — Gaussian AR(1) prior:
- z, log_z: shape (S, B, T) — S MC samples, B batch, T time steps
- Returns: (S, B, T) — per-timestep log prior densities
- Uses `torch.distributions.Normal` for the Gaussian log-prob

**`log_py_ssm(y, z, theta)`** — Poisson observation model:
- Returns: (S, B, T) — per-timestep log observation densities
- Evaluates `poisson_log_prob_continuous(y, z)` — trivial since z_t is directly the Poisson rate

### 3.3 NPE / SBI Architecture (cell B4)

**`CNNEmbedding`** — summary statistic network for NPE:
```
Input:  log1p(y)  reshaped to (B, 1, T)
Conv1d(1→16, kernel=7, padding=3) → ReLU → MaxPool1d(2)
Conv1d(16→32, kernel=5, padding=2) → ReLU → AdaptiveAvgPool1d(1)
Flatten → Linear(32→32) → ReLU
Output: (B, 32) embedding vector
```

The CNN processes the log-transformed count sequence and produces a fixed-size summary embedding. The `AdaptiveAvgPool1d(1)` collapses the time dimension, making the network agnostic to sequence length.

**SNPE with MAF:** The `sbi` library's `SNPE` with `density_estimator='maf'` trains a Masked Autoregressive Flow to model `q_SBI(θ | embed(y))`. Training uses 10,000 simulations, batch_size=128, up to 200 epochs with early stopping based on validation loss.

### 3.4 Training and Inference (cells B5–B6)

- Recognition net: D_theta=3, hidden_dim=64, n_epochs=300, batch_size=128, lr=3e-3
- Joint inference on a held-out example with θ_true = (ρ=0.8, q=0.3, log λ₀=0.5)
- T=50 time steps

---

## 4. Block C — Test Case 2: Epidemic Model (cells C1–C8)

### 4.1 Constants and Weight Vectors (cell C1)

- T=100 time steps, Kw=12 infectivity lags, Km=28 detection delay lags, P_DET=0.9
- **Infectivity weights w_k** (k=1,...,Kw): discretized from Gamma(shape=μ²/σ², rate=μ/σ²) with μ=4.8, σ=2.3. Gives the serial interval distribution — the relative contribution of infections from k days ago to today's reproduction number.
- **Delay weights m_k** (k=1,...,Km): discretized from the convolution of two Gamma distributions (incubation + onset-to-report), parameters (μ=5.3, σ=3.2) and (μ=5.5, σ=3.8). Gives the probability that a case infected on day s is detected on day s+k.

### 4.2 Simulator (cell C2 — `simulate_epidemic`)

**Parameters:** θ = (R₀, τ) with prior BoxUniform([0.5, 0.005], [2.5, 0.08])

**Step 1 — R_t: log-normal random walk:**
```
log(R_0) = log(R₀)
log(R_t) = log(R_{t-1}) + τ · ε_t,    ε_t ~ N(0,1)
R_t = clip(exp(log(R_t)), 0.1, 5.0)
```

**Step 2 — I_t: self-exciting Poisson renewal equation:**
```
I_0, ..., I_{Kw-1} ~ Poisson(50)    [burn-in seeding]
I_t ~ Poisson(R_t · Σ_{k=1}^{Kw} w_k · I_{t-k})    for t ≥ Kw
```

**Step 3 — D_t: multinomial attribution:**
```
A_{s,*} | I_s ~ Multinomial(I_s, [m_1·p_det, ..., m_Km·p_det, 1−p_det])
D_t = Σ_s A_{s,t}    (detections on day t from cases infected on day s)
```

This is the **exact generative model** used for simulation. The ELBO uses approximations of this model (see section 4.4).

### 4.3 Prior `log_pz_epi` (cell C4 — current implementation and known bug)

**Current implementation:** Self-exciting Poisson prior on I_t:
```python
# For t in [Kw, T): I_t ~ Poisson(R₀ · Σ_k w_k · I_{t-k})
lam = (R0 * (z_unf * w_flip).sum(-1)).clamp(min=1e-8)
lp_se = poisson_log_prob_continuous(z, lam)
# For t in [0, Kw): I_t ~ Poisson(I_INIT_MEAN=50)
lp_init = poisson_log_prob_continuous(z[:, :, :Kw], full_of(50.0))
return cat([lp_init, lp_se[:, :, Kw:]], dim=-1)
```
Vectorized via `F.pad + unfold` with `w_tensor.flip(0)` (matching the simulator's `np.dot(w, past[::-1])` convention).

**Known misspecification:** The simulator simulates I_t as Poisson count-valued, but the variational family q(z|y,θ) = LogNormal(μ,σ²) treats log(I_t) as the fundamental latent variable. The prior should therefore be placed on **log(I_t)**, not on I_t itself. The correct prior, consistent with the model as stated (log(I_t) following a normal random walk with step-size τ), is:
```python
lp0 = Normal(log(I_INIT_MEAN), tau).log_prob(log_z[..., :1])
lpt = Normal(log_z[..., :-1], tau).log_prob(log_z[..., 1:])
```
This is structurally identical to `log_pz_ssm` with ρ=1 and q=τ. The self-exciting Poisson prior has a zero fixed point (Poisson(0; 0) = 1), which combined with zero-padding creates catastrophic gradients that push the posterior toward I_t = 0.

### 4.4 Observation Model `log_py_epi_poisson` (cell C4)

**Poisson superposition approximation:**

The full marginal observation model (integrating out the attribution matrix A) is:
```
D_t = Σ_s Σ_k A_{s,t}  where  A_{s,t} | I_s ~ Poisson(I_s · m_{t-s} · p_det)
```
By the Poisson superposition theorem (sum of independent Poissons is Poisson), when I_s are independent Poisson variables:
```
D_t ~ Poisson(p_det · Σ_{k=1}^{Km} m_k · I_{t-k})
```
This is an **approximation** in the ELBO because I_s are not independent (they are correlated through the renewal equation). For Poisson I_s it is exact. Implementation:
```python
z_pad = F.pad(z.clamp(max=1e5), (Km, 0))       # (S, B, T+Km) — clamp prevents overflow
z_unf = z_pad.unfold(-1, Km, 1)[:, :, :T]      # (S, B, T, Km)
lam_D = P_DET * (z_unf * m_flip).sum(-1)        # (S, B, T)  — convolution with m
return poisson_log_prob_continuous(y, lam_D.clamp(1e-8))
```
`m_tensor.flip(0)` is used so that `m_flip[j]` aligns with `I_{t-Km+j}`, matching the causal convolution convention.

This replaced the original data-augmentation approach that sampled the attribution matrix A explicitly, which allocated tensors of shape `(B, D_max_t, Km)` where `D_max_t` could reach 5000+ for epidemic-scale counts, causing OOM crashes.

### 4.5 NPE / SBI (cell C5)

Uses the same `SNPE + MAF + CNNEmbedding` architecture as Block B, with:
- Prior: `BoxUniform([0.5, 0.005], [2.5, 0.08])` for (R₀, τ)
- 10,000 training simulations, batch_size=128, up to 200 epochs

### 4.6 Recognition Net Training (cell C6)

Uses generic `train_recognition_net` with:
- D_theta=2, hidden_dim=64, n_epochs=300, batch_size=128, lr=1e-3
- `log_pz_fn=log_pz_epi`, `log_py_fn=log_py_epi_poisson`

### 4.7 Posterior Predictive (cell C8)

Samples 200 `(θ_i, I_t^i)` pairs from joint_inference, rounds `E[I_t | D, θ_i]` to integers, then simulates D_t from the exact multinomial model. Reports 90% predictive interval for the observed detection counts D_t. This validates the fitted model by checking whether observed D_t falls within the predictive range.

---

## 5. Block D — Diagnostics (cells D1–D2)

### 5.1 ELBO Decomposition (cell D1)

Evaluates the three ELBO components separately on a batch of 32 training examples:
```
ELBO = E[log p(D|I)] + E[log p(I|θ)] − E[log q(I|D,θ)]
       ↑ observation  ↑ prior          ↑ variational entropy
```
Useful for diagnosing training failures: a very negative `E[log p(D|I)]` indicates poor reconstruction; a very negative `E[log p(I|θ)]` indicates prior misspecification; a very large `E[log q(I|D,θ)]` indicates the variational distribution is too concentrated.

### 5.2 Coverage Check (cell D2 — known bug)

For N_cov=30 held-out epidemic instances, evaluates empirical 90% CI coverage for I_t.

**Current (incorrect) implementation:**
```python
lo = exp(mu_i - 1.645 * sigma_i).mean(0)   # average of conditional 5th percentiles
hi = exp(mu_i + 1.645 * sigma_i).mean(0)   # average of conditional 95th percentiles
```
This computes the average of per-θ conditional quantiles, which is **not** the marginal quantile. By Jensen's inequality, `E[exp(μ - 1.645σ)] ≥ exp(E[μ] - 1.645·E[σ])` does not hold in general, and averaging conditional low quantiles underestimates the true marginal width — leading to over-optimistic coverage estimates.

**Correct implementation** (matches `joint_inference`): draw samples from each conditional LogNormal, pool across θ, then compute quantiles over the pooled samples.

---

## 6. Assumptions Summary

| Assumption | Where | Description |
|---|---|---|
| Factorized posterior | A3 | `q(θ,z|y) = q_SBI(θ|y)·q_SVI(z|y,θ)` — ignores posterior correlation between θ and z |
| Mean-field across time | A3 | `q(z|y,θ) = Π_t LogNormal(μ_t, σ_t²)` — no temporal correlations in variational family |
| LogNormal variational family | A3 | Continuous relaxation of discrete non-negative counts; enables reparameterization |
| Continuous Poisson log-prob | A2 | `lgamma` extension — exact for integer x, smooth surrogate for real x > 0 |
| Poisson superposition | C4 | `D_t ~ Poisson(p_det · Σ m_k I_{t-k})` — exact marginal for independent Poisson I_s; approximate for correlated I_s |
| Constant detection probability | C2 | `p_det = 0.9`, fixed across all time steps and individuals |
| Fixed infectivity profile | C1 | `w_k` fixed from Gamma(μ=4.8, σ=2.3); not inferred as part of θ |
| Fixed delay distribution | C1 | `m_k` fixed from convolution of two Gammas; not inferred as part of θ |
| R_t is log-normally random walked | C2 | `log(R_t) = log(R_{t-1}) + τ·ε_t`; no covariate dependence, no seasonality |

---

## 7. Architecture Choices and Rationale

| Choice | Current Setting | Rationale | Alternative |
|---|---|---|---|
| GRU (unidirectional) | `nn.GRU(..., bidirectional=False)` | Simpler; sequential structure | BiGRU uses future context → better posterior estimates |
| LogNormal variational family | `q(z_t) = LN(μ_t, σ_t²)` | Non-negative support, reparameterizable | Gamma, log-Normal flows, sequential VAE |
| MAF for NPE | `density_estimator='maf'` | Flexible; standard in SBI literature | Neural Spline Flow (more expressive), MDN (simpler) |
| CNN embedding for NPE | Two Conv1d layers + AdaptiveAvgPool | Efficient 1D feature extraction | RNN, transformer, handcrafted summary statistics |
| n_mc=1 ELBO samples | `n_mc=1` | Low compute; variance averaged over T | `n_mc>1` reduces gradient variance at memory cost |
| `log1p(y)` GRU input | `torch.log1p(y)` | Compresses large count range | Raw counts risk gradient issues for large y_t |
| `log_sigma` clamping | `[-4.0, 0.5]` | Prevents σ → ∞ and ELBO spikes | Learned bounds, soft clamping via sigmoid |
| Adam + CosineAnnealingLR | `lr=1e-3`, `T_max=n_epochs` | Stable convergence, no manual LR tuning | SGD+momentum, constant LR, warmup schedules |
| Gradient clipping | `max_norm=1.0` | Critical for epidemic model stability | Larger clip (less restrictive) can cause instability |

---

## 8. Known Issues and Areas for Improvement

### 8.1 Critical Bugs (affecting correctness)

**1. Wrong prior in `log_pz_epi` (cell C4)**
The self-exciting Poisson prior `I_t ~ Poisson(R₀·Σ w_k I_{t-k})` is inconsistent with the LogNormal variational family, which operates on log(I_t). The zero fixed point of the Poisson(0;0)=1 causes posterior collapse toward I_t=0. The correct prior is:
```python
log(I_t) | log(I_{t-1}), τ ~ Normal(log(I_{t-1}), τ²)
log(I_0) ~ Normal(log(I_INIT_MEAN), τ²)
```

**2. Coverage check uses averaged conditional quantiles (cell D2)**
`lo = exp(μ - 1.645σ).mean(0)` is not the marginal 5th percentile. Fix: pool samples from all conditional distributions and compute quantiles over the pool.

### 8.2 Numerical Instability

**3. ELBO spikes during epidemic training (cell C6)**
Training exhibits occasional large negative spikes (magnitude ~10¹³). Root cause: when σ_t is near its maximum (σ_max = e^0.5 ≈ 1.65), a 3σ MC sample gives log_z ≈ μ + 5, z ≈ e^(μ+5). For large μ, this produces λ_D >> 10⁵ in the observation term, and log p(D; λ_D) ≈ −λ_D × T. Mitigations in place: `z.clamp(max=1e5)`, `log_sigma_max=0.5`, `grad_clip=1.0`. Further reducing `log_sigma_max` to 0.0–0.3 would improve stability.

### 8.3 Structural Approximations

**4. Unidirectional GRU misses future observations**
The recognition network computes μ_t and σ_t using only y_1, ..., y_t. A true bidirectional GRU or attention-based architecture would condition on the full sequence, providing better posterior estimates — especially for early time steps where t ≪ T.

**5. Mean-field approximation loses temporal correlations**
The LogNormal variational family factorized across time steps cannot capture the posterior dependence between z_t and z_{t+1}. For epidemic trajectories with strong serial correlation (driven by small τ, i.e., nearly constant R_t), this leads to posterior widths that are wider than necessary. A sequential VAE or autoregressive normalizing flow over the path would be more expressive.

**6. Simulator vs ELBO model mismatch**
The simulator uses the exact discrete-time renewal equation (I_s are correlated Poissons). The Poisson superposition approximation in `log_py_epi_poisson` is exact only when I_s are independent Poissons. In practice, the correlated structure of the renewal process makes this an approximation. For small R₀ (near-linear regime) the correlation is weak and the approximation is good; for large R₀ (explosive growth) the approximation deteriorates.

### 8.4 Modelling Simplifications

**7. GRU boundary effect at t=0**
The GRU hidden state is zero-initialized. For t=0, 1, ..., the network has little context and may produce biased (μ_t, σ_t). A learned initial hidden state, or warmup with a few pre-observation steps, could improve early-time estimates.

**8. Initial epidemic phase not modelled (cells C2 vs C4)**
The simulator seeds Kw=12 days of initial infections from Poisson(50) before the observed window. The ELBO prior does not model this burn-in phase explicitly — it starts from t=0 assuming a flat prior or random walk from a fixed mean. The model therefore cannot correctly infer the epidemic state at the very beginning of the observation window.

**9. Fixed infectivity and delay parameters**
Both w_k (serial interval) and m_k (reporting delay) are assumed to be known constants. In practice these are uncertain and depend on the pathogen and healthcare system. A fully Bayesian treatment would include them in θ and either infer them from data or marginalise over uncertainty.

**10. No covariate effects or changepoints in R_t**
R_t follows a simple log-normal random walk. No covariates (interventions, mobility, seasonality) are included. Extending the model to incorporate external regressors in the R_t process would be straightforward but requires changes to both the simulator and the prior.

**11. NPE sample efficiency**
NPE with 10,000 simulations may undersample the parameter space, particularly in corners of the prior where epidemics die out early (low R₀, high τ) and D_t ≈ 0 throughout. Sequential NPE (SNPE-C) with adaptive proposal would focus simulations on the posterior-relevant region.

---

## 9. File and Cell Index

| Block | Cell ID | Content |
|---|---|---|
| A | cell-2 | Imports, seeds |
| A | cell-3 | `poisson_log_prob_continuous`, `log_q_lognormal` |
| A | cell-4 | `RecognitionNet`, `compute_elbo`, `train_recognition_net`, `joint_inference` |
| B | cell-6 | SSM simulator, training data generation |
| B | cell-7 | SSM training examples visualization |
| B | cell-8 | `log_pz_ssm`, `log_py_ssm` |
| B | cell-9 | `CNNEmbedding`, NPE training for SSM |
| B | cell-10 | Recognition net training for SSM |
| B | cell-11 | Joint inference and visualization for SSM |
| C | cell-13 | Epidemic constants, `make_infectivity_weights`, `make_delay_weights` |
| C | cell-14 | `simulate_epidemic`, epidemic training data |
| C | cell-15 | Epidemic training examples visualization |
| C | cell-16 | `log_pz_epi`, `log_py_epi_poisson` |
| C | cell-17 | NPE training for epidemic |
| C | cell-18 | Recognition net training for epidemic |
| C | cell-19 | Joint inference and visualization for epidemic |
| C | cell-20 | Posterior predictive for D_t |
| D | cell-22 | ELBO decomposition, training curve comparison |
| D | cell-23 | Coverage check for I_t |
