# Corrected Poisson global independence proposal. No block updates.
# This file is sourced by functions_MCMC_R.R and is part of the pinned reference.

renewal_intensity <- function(kappa, L, lambda_cap=Inf) {
  if (any(!is.finite(kappa)) || any(kappa < 0) || any(!is.finite(L)) ||
      length(lambda_cap) != 1 || is.na(lambda_cap) || lambda_cap <= 0) {
    stop("invalid renewal intensity arguments")
  }
  # Evaluate in log space: zero infectiousness remains zero, even for large L.
  out <- pmin(lambda_cap, exp(pmin(log(kappa) + L, log(lambda_cap))))
  out[kappa == 0] <- 0
  out
}

renewal_means <- function(I, L, w, lambda_cap=Inf) {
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

global_proposal_psi <- function(I, L, D, M, w, mu.0, em.iter, lambda_cap=Inf) {
  psi <- f.psi(I, L, D, M, w, mu.0=mu.0, iter=em.iter, lambda_cap=lambda_cap)
  if (any(!is.finite(psi)) || any(psi < 0)) stop("non-finite proposal intensity")
  # Proposal regularization only; neither the target nor infections are floored.
  # The same deterministic map is used in forward and reverse proposal densities.
  pmax(psi, 1e-12)
}

draw_global_I <- function(I, L, D, w, M, mu.0, em.iter=1, lambda_cap=Inf,
                          psi=NULL) {
  kw <- length(w); n <- length(L); km <- n - length(D) + 1L
  if (is.null(psi)) psi <- global_proposal_psi(I,L,D,M,w,mu.0,em.iter,lambda_cap)
  A <- matrix(0, n, length(D))
  pi <- as.numeric(crossprod(M, psi))
  for (t in seq_along(D)) {
    if (D[t] == 0) next
    if (!is.finite(pi[t]) || pi[t] <= 0) stop("positive detections have no proposal support")
    support <- which(M[,t] > 0)
    A[support,t] <- as.vector(rmultinom(1, D[t], psi[support] * M[support,t]))
  }
  B <- rowSums(A); b <- rowSums(M)
  if (any(b > 1 + 1e-12) || any(b < 0)) stop("invalid detection probabilities")
  outside <- pmax(0, 1-b)
  proposed <- c(rpois(kw, mu.0), numeric(n)); lambda <- numeric(n)
  for (s in seq_len(n)) {
    lambda[s] <- renewal_intensity(sum(w * proposed[s + kw - seq_len(kw)]),
                                    L[s], lambda_cap)
    proposed[kw+s] <- B[s] + rpois(1, outside[s] * lambda[s])
  }
  list(I=proposed, B=B, A=A, A.1=if (km > 1) A[seq.int(2,km),1] else numeric(0),
       lambda=lambda, psi=psi, pi=pi)
}

global_state_supported <- function(I, B, D, L, w, M, mu.0, lambda_cap=Inf) {
  kw <- length(w); counts <- c(I,B)
  if (any(!is.finite(counts)) || any(counts < 0) || any(counts != floor(counts)) ||
      any(B > I[-seq_len(kw)]) || sum(B) != sum(D)) return(FALSE)
  if (any(I[seq_len(kw)][mu.0 == 0] > 0)) return(FALSE)
  outside <- pmax(0, 1-rowSums(M))
  if (any(I[-seq_len(kw)][outside == 0] != B[outside == 0])) return(FALSE)
  lambda <- renewal_means(I,L,w,lambda_cap)
  all(is.finite(dpois(I[-seq_len(kw)],lambda,log=TRUE)))
}

global_I_log_acceptance <- function(I, B, proposed, L, D, w, M, mu.0,
                                     em.iter=1, lambda_cap=Inf) {
  if (!global_state_supported(I,B,D,L,w,M,mu.0,lambda_cap)) {
    stop("current global state is outside target support")
  }
  if (!global_state_supported(proposed$I,proposed$B,D,L,w,M,mu.0,lambda_cap)) return(-Inf)
  reverse_psi <- global_proposal_psi(proposed$I,L,D,M,w,mu.0,em.iter,lambda_cap)
  reverse_pi <- as.numeric(crossprod(M,reverse_psi))
  b <- rowSums(M)
  lambda <- renewal_means(I,L,w,lambda_cap)
  forward_weight <- count_log_ratio(proposed$B,proposed$lambda,proposed$psi) -
    sum(b * proposed$lambda)
  reverse_weight <- count_log_ratio(B,lambda,reverse_psi) - sum(b * lambda)
  forward_weight - reverse_weight + count_log_ratio(D,proposed$pi,reverse_pi)
}

update_I_global_poisson <- function(I, B, D, L, w, M, mu.0,
                                     em.iter=1, lambda_cap=Inf) {
  proposed <- draw_global_I(I,L,D,w,M,mu.0,em.iter,lambda_cap)
  acc <- global_I_log_acceptance(I,B,proposed,L,D,w,M,mu.0,em.iter,lambda_cap)
  list(I.star=proposed$I, B.star=proposed$B, A.1=proposed$A.1, acc=acc)
}

# Independent, explicit augmented densities used by reference validation.
global_augmented_log_target <- function(I, A, L, w, M, mu.0, lambda_cap=Inf) {
  kw <- length(w); b <- rowSums(M); dynamic <- I[-seq_len(kw)]
  if (any(dynamic < rowSums(A))) return(-Inf)
  ans <- sum(dpois(I[seq_len(kw)],mu.0,log=TRUE)) +
    sum(dpois(dynamic,renewal_means(I,L,w,lambda_cap),log=TRUE))
  for (s in seq_along(L)) {
    ans <- ans + dmultinom(c(A[s,],dynamic[s]-sum(A[s,])),
                           prob=c(M[s,],max(0,1-b[s])),log=TRUE)
  }
  ans
}

global_augmented_log_proposal <- function(I, A, from_I, L, D, w, M, mu.0,
                                          em.iter=1, lambda_cap=Inf) {
  kw <- length(w); psi <- global_proposal_psi(from_I,L,D,M,w,mu.0,em.iter,lambda_cap)
  if (any(colSums(A) != D)) return(-Inf)
  ans <- sum(dpois(I[seq_len(kw)],mu.0,log=TRUE))
  for (t in seq_along(D)) ans <- ans + dmultinom(A[,t],prob=psi*M[,t],log=TRUE)
  U <- I[-seq_len(kw)]-rowSums(A)
  ans + sum(dpois(U,pmax(0,1-rowSums(M))*renewal_means(I,L,w,lambda_cap),log=TRUE))
}
