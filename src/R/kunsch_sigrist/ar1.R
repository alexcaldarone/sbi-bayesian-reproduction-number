# Adapted from Hans Künsch and Fabio Sigrist. See SOURCE.md for attribution.
# Global Poisson updates for all fixed-parameter AR(1) fits.

renewal_intensity <- function(kappa, L, lambda_cap) {
  if (any(!is.finite(kappa)) || any(kappa < 0) || any(!is.finite(L)) ||
    length(lambda_cap) != 1 || is.na(lambda_cap) || lambda_cap <= 0) {
    stop("invalid renewal intensity arguments")
  }
  # Evaluate in log space: zero infectiousness remains zero, even for large L.
  out <- pmin(lambda_cap, exp(pmin(log(kappa) + L, log(lambda_cap))))
  out[kappa == 0] <- 0
  out
}

renewal_means <- function(I, L, w, lambda_cap) {
  kw <- length(w)
  kappa <- vapply(seq_along(L), function(s) sum(w * I[s + kw - seq_len(kw)]), 0.0)
  renewal_intensity(kappa, L, lambda_cap)
}

count_log_ratio <- function(count, numerator, denominator) {
  keep <- count > 0
  if (any(!is.finite(count)) || any(count < 0) ||
    any(numerator < 0) || any(denominator <= 0)) stop("invalid weighted log ratio")
  sum(count[keep] * (log(numerator[keep]) - log(denominator[keep])))
}

global_proposal_psi <- function(I, L, D, M, w, em.iter, lambda_cap) {
  rate <- function(kappa, L) renewal_intensity(kappa, L, lambda_cap)
  psi <- proposal_means(I, L, D, M, w, em.iter, rate)
  if (any(!is.finite(psi)) || any(psi < 0)) stop("non-finite proposal intensity")
  # Proposal regularization only; neither the target nor infections are floored.
  # The same deterministic map is used in forward and reverse proposal densities.
  pmax(psi, 1e-12)
}

draw_global_I <- function(I, L, D, w, M, mu.0, em.iter = 1, lambda_cap) {
  kw <- length(w)
  n <- length(L)
  psi <- global_proposal_psi(I, L, D, M, w, em.iter, lambda_cap)
  A <- matrix(0, n, length(D))
  pi <- as.numeric(crossprod(M, psi))
  for (t in seq_along(D)) {
    if (D[t] == 0) next
    if (!is.finite(pi[t]) || pi[t] <= 0) stop("positive detections have no proposal support")
    support <- which(M[, t] > 0)
    A[support, t] <- as.vector(rmultinom(1, D[t], psi[support] * M[support, t]))
  }
  B <- rowSums(A)
  b <- rowSums(M)
  if (any(b > 1 + 1e-12) || any(b < 0)) stop("invalid detection probabilities")
  outside <- pmax(0, 1 - b)
  proposed <- c(rpois(kw, mu.0), numeric(n))
  lambda <- numeric(n)
  for (s in seq_len(n)) {
    lambda[s] <- renewal_intensity(
      sum(w * proposed[s + kw - seq_len(kw)]),
      L[s], lambda_cap
    )
    proposed[kw + s] <- B[s] + rpois(1, outside[s] * lambda[s])
  }
  list(
    I = proposed, B = B, A = A,
    lambda = lambda, psi = psi, pi = pi
  )
}

global_state_supported <- function(I, B, D, L, w, M, mu.0, lambda_cap) {
  kw <- length(w)
  counts <- c(I, B)
  if (any(!is.finite(counts)) || any(counts < 0) || any(counts != floor(counts)) ||
    any(B > I[-seq_len(kw)]) || sum(B) != sum(D)) return(FALSE)
  if (any(I[seq_len(kw)][mu.0 == 0] > 0)) return(FALSE)
  outside <- pmax(0, 1 - rowSums(M))
  if (any(I[-seq_len(kw)][outside == 0] != B[outside == 0])) return(FALSE)
  lambda <- renewal_means(I, L, w, lambda_cap)
  all(is.finite(dpois(I[-seq_len(kw)], lambda, log = TRUE)))
}

global_I_log_acceptance <- function(I, B, proposed, L, D, w, M, mu.0,
                                    em.iter = 1, lambda_cap) {
  if (!global_state_supported(I, B, D, L, w, M, mu.0, lambda_cap)) {
    stop("current global state is outside target support")
  }
  if (!global_state_supported(proposed$I, proposed$B, D, L, w, M, mu.0, lambda_cap)) return(-Inf)
  reverse_psi <- global_proposal_psi(proposed$I, L, D, M, w, em.iter, lambda_cap)
  reverse_pi <- as.numeric(crossprod(M, reverse_psi))
  b <- rowSums(M)
  lambda <- renewal_means(I, L, w, lambda_cap)
  forward_weight <- count_log_ratio(proposed$B, proposed$lambda, proposed$psi) -
    sum(b * proposed$lambda)
  reverse_weight <- count_log_ratio(B, lambda, reverse_psi) - sum(b * lambda)
  forward_weight - reverse_weight + count_log_ratio(D, proposed$pi, reverse_pi)
}

update_I_global_poisson <- function(I, B, D, L, w, M, mu.0,
                                    em.iter = 1, lambda_cap) {
  proposed <- draw_global_I(I, L, D, w, M, mu.0, em.iter, lambda_cap)
  acc <- global_I_log_acceptance(I, B, proposed, L, D, w, M, mu.0, em.iter, lambda_cap)
  list(I.star = proposed$I, B.star = proposed$B, acc = acc)
}

initial_ar1 <- function(D, w, M, mu.0, lambda_cap) {
  start <- initial_trajectory(D, w, M, mu.0)
  for (attempt in seq_len(1000)) {
    proposal <- draw_global_I(start$I, start$L, D, w, M, mu.0, lambda_cap = lambda_cap)
    if (global_state_supported(proposal$I, proposal$B, D, start$L, w, M, mu.0, lambda_cap)) {
      return(list(I = proposal$I, B = proposal$B, L = start$L))
    }
  }
  stop("unable to construct a supported initial state")
}

# Gaussian Metropolis proposal for L given I and the precomputed AR(1) prior.
update_ar1_L <- function(L, I, w, prior, lambda_cap) {
  K.w <- length(w)
  nL <- length(L)
  kappa <- rep(NA, nL) #  = E( I_s | I_{s-(1:K.w)}, L)/R_s  under p
  for (s in (1:nL)) kappa[s] <- sum(w * I[s + K.w - (1:K.w)])
  I.obs <- I[K.w + (1:nL)]
  lam.L <- renewal_intensity(kappa, L, lambda_cap)
  p.prior.L <- -0.5 * as.numeric(t(L - prior$mu) %*% prior$Q %*% (L - prior$mu))
  p.L <- p.prior.L + sum(dpois(I.obs, lam.L, log = TRUE)) # capped Poisson target
  ## drawing the new proposal M
  Q.L <- prior$Q
  Q <- Q.L + diag(lam.L)
  b <- prior$natural + I.obs - (1 - L) * lam.L # defines the mean of the proposal
  U <- chol(Q)
  z <- rnorm(nL)
  M <- backsolve(U, z + backsolve(U, b, transpose = TRUE))
  q.M.L <- -0.5 * sum(z^2) + sum(log(diag(U)))
  # log density for proposing the move L -> M
  ## Computing other terms needed for the acceptance probability
  ## precision matrix Q and vector b for M instead of L
  lam.M <- renewal_intensity(kappa, M, lambda_cap)
  Q <- Q + diag(lam.M - lam.L) # replacing lam.L by lam.M
  b <- b + (1 - L) * lam.L - (1 - M) * lam.M
  p.prior.M <- -0.5 * as.numeric(t(M - prior$mu) %*% prior$Q %*% (M - prior$mu))
  p.M <- p.prior.M + sum(dpois(I.obs, lam.M, log = TRUE))
  U <- chol(Q)
  z <- U %*% L - backsolve(U, b, transpose = TRUE)
  q.L.M <- -0.5 * sum(z^2) + sum(log(diag(U))) # log q(L | M,I)
  p.acc <- p.M - p.L + q.L.M - q.M.L
  return(list(M = M, acc = c(p.M, p.L, q.L.M, q.M.L, p.acc)))
}
