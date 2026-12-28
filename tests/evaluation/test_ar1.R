#!/usr/bin/env Rscript
# Independent augmented-density checks and a tiny enumerable posterior.
args <- commandArgs(trailingOnly = TRUE)
repo <- if (length(args)) args[1] else "."
out <- if (length(args) > 1) args[2] else "experiments/01_paired_recovery/outputs/target_validation.json"
source(file.path(repo, "src/R/kunsch_sigrist/common.R"))
source(file.path(repo, "src/R/kunsch_sigrist/ar1.R"))

# Independent, explicit augmented densities used by reference validation.
global_augmented_log_target <- function(I, A, L, w, M, mu.0, lambda_cap = Inf) {
  kw <- length(w)
  b <- rowSums(M)
  dynamic <- I[-seq_len(kw)]
  if (any(dynamic < rowSums(A))) return(-Inf)
  ans <- sum(dpois(I[seq_len(kw)], mu.0, log = TRUE)) +
    sum(dpois(dynamic, renewal_means(I, L, w, lambda_cap), log = TRUE))
  for (s in seq_along(L)) {
    ans <- ans + dmultinom(c(A[s, ], dynamic[s] - sum(A[s, ])),
      prob = c(M[s, ], max(0, 1 - b[s])), log = TRUE
    )
  }
  ans
}

global_augmented_log_proposal <- function(I, A, from_I, L, D, w, M, mu.0,
                                          em.iter = 1, lambda_cap = Inf) {
  kw <- length(w)
  psi <- global_proposal_psi(from_I, L, D, M, w, em.iter, lambda_cap)
  if (any(colSums(A) != D)) return(-Inf)
  ans <- sum(dpois(I[seq_len(kw)], mu.0, log = TRUE))
  for (t in seq_along(D)) ans <- ans + dmultinom(A[, t], prob = psi * M[, t], log = TRUE)
  U <- I[-seq_len(kw)] - rowSums(A)
  ans + sum(dpois(U, pmax(0, 1 - rowSums(M)) * renewal_means(I, L, w, lambda_cap), log = TRUE))
}

set.seed(20261129)
w <- 1
m <- c(.75, .25)
T <- 5L
M <- f.detect.const(m, T, 1)
L <- rep(log(.3), 6)
mu0 <- .7
checks <- list()
max_error <- 0
checked <- 0L
impossible <- 0L
for (cap in c(Inf, .4)) for (D in list(rep(0, T), rep(1, T))) {
  for (attempt in seq_len(1000)) {
    current <- draw_global_I(rep(1, 7), L, D, w, M, mu0, lambda_cap = cap)
    if (global_state_supported(current$I, current$B, D, L, w, M, mu0, cap)) break
  }
  stopifnot(global_state_supported(current$I, current$B, D, L, w, M, mu0, cap))
  for (i in seq_len(150)) {
    candidate <- draw_global_I(current$I, L, D, w, M, mu0, lambda_cap = cap)
    fast <- global_I_log_acceptance(current$I, current$B, candidate, L, D, w, M, mu0, lambda_cap = cap)
    exact <- global_augmented_log_target(candidate$I, candidate$A, L, w, M, mu0, cap) -
      global_augmented_log_target(current$I, current$A, L, w, M, mu0, cap) +
      global_augmented_log_proposal(current$I, current$A, candidate$I, L, D, w, M, mu0, lambda_cap = cap) -
      global_augmented_log_proposal(candidate$I, candidate$A, current$I, L, D, w, M, mu0, lambda_cap = cap)
    stopifnot(all(colSums(candidate$A) == D), all(candidate$I[-1] >= candidate$B))
    if (is.finite(fast)) {
      stopifnot(is.finite(exact), abs(fast - exact) < 1e-9)
      max_error <- max(max_error, abs(fast - exact))
      checked <- checked + 1L
    } else {
      stopifnot(identical(fast, -Inf), identical(exact, -Inf))
      impossible <- impossible + 1L
    }
    if (log(runif(1)) < fast) current <- candidate
  }
}
# D=0 and m=(.75,.25) force all interior infection counts to zero. Only the
# seed and first latent count vary: enumerate their joint posterior directly.
cap <- .4
D <- rep(0, T)
grid <- expand.grid(seed = 0:20, first = 0:20)
mass <- with(grid, dpois(seed, mu0) * dpois(first, pmin(.3 * seed, cap)) *
  .75^first * dpois(0, pmin(.3 * first, cap)))
normalizer <- sum(mass)
probability <- mass / normalizer
truth <- c(
  sum(grid$seed * probability), sum(grid$first * probability),
  sum(probability[grid$seed == 0]), sum(probability[grid$first == 0])
)
# Union bound for omitted prior seed / capped first-count tails, divided by
# the included likelihood normalizer, bounds posterior truncation error.
tail_bound <- (ppois(20, mu0, lower.tail = FALSE) + ppois(20, cap, lower.tail = FALSE)) / normalizer
current <- draw_global_I(rep(1, 7), L, D, w, M, mu0, lambda_cap = cap)
draws <- matrix(0, 12000, 4)
accepted <- 0L
for (i in seq_len(14000)) {
  candidate <- draw_global_I(current$I, L, D, w, M, mu0, lambda_cap = cap)
  acc <- global_I_log_acceptance(current$I, current$B, candidate, L, D, w, M, mu0, lambda_cap = cap)
  if (log(runif(1)) < acc) {
    current <- candidate
    accepted <- accepted + 1L
  }
  stopifnot(all(current$I[3:7] == 0))
  if (i > 2000) draws[i - 2000, ] <- c(current$I[1:2], current$I[1:2] == 0)
}
ess <- as.numeric(coda::effectiveSize(draws))
mcse <- apply(draws, 2, sd) / sqrt(ess)
error <- abs(colMeans(draws) - truth)
stopifnot(
  tail_bound < 1e-12, all(ess > 400), all(error < 6 * mcse + .002),
  any(draws[, 1] == 0), any(draws[, 1] > 0), any(draws[, 2] > 0)
)
intensity <- renewal_intensity(c(0, 1), c(1000, 1000), 1e7)
stopifnot(identical(intensity, c(0, 1e7)))
# Fully extinct process: lambda0=0 and D=0 must not acquire ghost infections.
extinct <- draw_global_I(rep(0, 7), L, D, w, M, 0, lambda_cap = cap)
stopifnot(all(extinct$I == 0), all(extinct$B == 0))
report <- list(
  passed = TRUE, seed = 20261129, density_checks = checked,
  impossible_proposals_rejected = impossible, max_log_acceptance_error = max_error,
  enumeration = list(
    max_count = 20, truncation_probability_bound = tail_bound,
    quantities = c("seed_mean", "first_latent_mean", "seed_zero_probability", "first_latent_zero_probability"),
    exact = truth, estimated = colMeans(draws), mcse = mcse, ess = ess,
    retained_draws = nrow(draws), acceptance = accepted / 14000
  ),
  zero_infections_preserved = TRUE, overflow_safe_cap = TRUE,
  common_md5 = unname(tools::md5sum(file.path(repo, "src/R/kunsch_sigrist/common.R"))),
  sampler_md5 = unname(tools::md5sum(file.path(repo, "src/R/kunsch_sigrist/ar1.R"))),
  r_version = R.version.string
)
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
jsonlite::write_json(report, out, auto_unbox = TRUE, pretty = TRUE, digits = NA)
cat("PASS: augmented densities, enumerable posterior, zero support and intensity cap\n")
