# Adapted from Hans Künsch and Fabio Sigrist. See SOURCE.md for attribution.
# Detection probabilities, allocation, EM and Gaussian precision matrices.

f.detect.const <- function(m.0,T,K.w){
  ## Purpose: Computing the matrix m ((K+T-1) x T) of detection probabilities
  ##          in the time-invariant case
  ## Arguments: m.0 = delay distribution (length K.m)
  ##            T = length of detection period
  ##            K.w = length of infectivity profile. If K.w > K.m
  ##                  the first K.w-K.m rows of m are zero.
  ## Value: m = ((T+K-1) x T)matrix
  ##        m[i,j] = P(infection of day i-K is detected on day j)
  K.m <- length(m.0)
  K <- max(K.w,K.m)
  m <- matrix(0,nrow=T+K-1,ncol=T)
  for (s in ((1-K.m):(T-1))) {
    k.1 <- max(1-s,1) # ensures t=s+k.1>=1
    k.2 <- min(T-s,K.m) # ensures t=s+k-2<=T
    m[s+K,s+(k.1:k.2)] <- m.0[k.1:k.2]
  }
  m
}

bal.sample <- function(size=length(prob), prob) {
  ## Purpose: generating a balanced sample from (1,2,..,length(prob))
  ##          with additional output
  ## ----------------------------------------------------------------------
  ## Arguments: size=sample size
  ##            prob=vector of probabilites
  ## Results: mult=multiplicities of each value in the sample
  ##          index=index of values appearing in the sample
  ## ----------------------------------------------------------------------
  ## Author: Hans-Ruedi Kuensch, Date:  9 Jun 2005, 14:22
  w <- floor(size*cumsum(prob) + runif(1))
  w <- w-c(0,w[-length(prob)]) # multiplicities
  list(mult=w,index=rep(1:length(prob),w))
}

f.EM <- function( D, M, em.iter, psi.0){
  ## EM-algorithm to estimate psi = E(I | D).
  ## Arguments: D = deteceted cases (length T)
  ##            M = Matrix of delay distributions ((T+K-1)x(T-1)-matrix)
  ##            psi.0 = initial value (length T+K-1)
  ##            n.iter = number of EM iterations
  ## Value: List of 2 matrices
  ##        psi = iterates of psi by the EM-algorithm
  ##        pi.D = iterates of E(D) under psi.
  ##               The fixpoint of the EM-algorithm has D=pi.D
  ## If K.w>K.m, then r=K.w-K.m rows of M are zero and the first r values
  ## of psi are not defined. The psi's returned by the code have only length
  ## T+K-1-r. Currently M[T+K-1,T] must not be zero, I still have to
  ## take care of this.
  ## Version: April 26 HK
  T <- length(D)
  T1 <- T-1
  K <- nrow(M) - T1
  r <- min((1:nrow(M))[M[,1]>0])-1
  if (r>0) {
    M <- M[-(1:r),]
    psi.0 <- psi.0[-(1:r)]
  }
  psi <- matrix(psi.0,nrow=length(psi.0),ncol=em.iter+1)
  q <- apply(M,1,sum) # P(infection on day s detected in period 1:T)
  pi.D <- matrix(t(M)%*%psi.0,nrow=T,ncol=em.iter+1)
  # expected detections under psi
  for (n in (1:em.iter)) {
    ## Avoid 0/0 when a simulated epidemic is extinct (or when a boundary
    ## day has no supported infection ages).  Such observations carry no
    ## allocation information, so their E-step ratio is zero.  Rows with
    ## q=0 are outside the observation support and remain zero.
    ratio <- rep(0, T)
    supported <- pi.D[,n] > 0
    ratio[supported] <- D[supported] / pi.D[supported,n]
    psi.next <- rep(0, length(psi[,n]))
    supported.rows <- q > 0
    update <- as.numeric(M %*% ratio)
    psi.next[supported.rows] <- psi[supported.rows,n] *
      update[supported.rows] / q[supported.rows]
    psi.next[!is.finite(psi.next)] <- 0
    psi[,n+1] <- psi.next
    pi.D[,n+1] <- t(M)%*%psi[,n+1]
  }
  list(psi=psi,pi.D=pi.D)
}

build.L.prior <- function(nL, latent_prior=c("rw", "ar1"), sigma=1.5,
                          tau=0.02, phi=0.95, innovation_sigma=0.08,
                          mu=NULL) {
  ## Return the Gaussian-prior precision Q and mean vector for L.
  ## The AR(1) prior is stationary around a possibly time-varying deterministic
  ## mean: L_t - mu_t = phi * (L_{t-1} - mu_{t-1}) + eps_t.
  latent_prior <- match.arg(latent_prior)
  if (is.null(mu)) mu <- rep(0, nL)
  if (length(mu) == 1) mu <- rep(mu, nL)
  if (length(mu) != nL || any(!is.finite(mu))) {
    stop("mu must be NULL, scalar, or a finite vector with length(L)")
  }
  if (latent_prior == "rw") {
    if (!is.finite(sigma) || sigma <= 0 || !is.finite(tau) || tau <= 0) {
      stop("sigma and tau must be finite and positive for the random-walk prior")
    }
    Q <- diag(c(1, rep(2, max(nL - 2, 0)), if (nL > 1) 1 else NULL) / tau^2)
    if (nL == 1) Q <- matrix(1 / tau^2, nrow=1, ncol=1)
    Q[1, 1] <- Q[1, 1] + 1 / sigma^2
    if (nL > 1) {
      Q[cbind(1:(nL - 1), 2:nL)] <- -1 / tau^2
      Q[cbind(2:nL, 1:(nL - 1))] <- -1 / tau^2
    }
    ## The Swiss random walk is centred at zero. Accepting mu here would silently
    ## change its meaning, so reject it explicitly.
    if (any(mu != 0)) stop("a non-zero mean is only supported for latent_prior='ar1'")
  } else {
    if (!is.finite(phi) || abs(phi) >= 1) stop("AR(1) phi must satisfy abs(phi) < 1")
    if (!is.finite(innovation_sigma) || innovation_sigma <= 0) {
      stop("AR(1) innovation_sigma must be finite and positive")
    }
    Q <- matrix(0, nrow=nL, ncol=nL)
    if (nL == 1) {
      Q[1, 1] <- (1 - phi^2) / innovation_sigma^2
    } else {
      diag(Q) <- c(1, rep(1 + phi^2, max(nL - 2, 0)), 1) / innovation_sigma^2
      Q[cbind(1:(nL - 1), 2:nL)] <- -phi / innovation_sigma^2
      Q[cbind(2:nL, 1:(nL - 1))] <- -phi / innovation_sigma^2
    }
  }
  list(Q=Q, mu=as.numeric(mu), natural=as.numeric(Q %*% mu))
}

# Initial trajectory from ten EM steps (Künsch and Sigrist, 2022).
# The positive starting guess keeps log ratios finite. The AR(1) chain
# draws its feasible infection counts separately and can visit zero.
initial_trajectory <- function(D, w, M, mu.0) {
  kw <- length(w)
  n <- nrow(M)
  km <- n - length(D) + 1L
  psi <- c(rep(D[1], km - 10), D, rep(D[length(D)], 9))
  psi <- f.EM(D, M, em.iter = 10, psi)$psi[, 11]
  psi <- mu.0[kw] + pmin(1, 2 * seq_len(n) / km) * (psi - mu.0[kw])
  I <- pmax(c(rpois(kw, mu.0), round(psi)), 1)
  L <- numeric(n)
  for (s in seq_len(n)) L[s] <- log(I[kw + s] / sum(w * I[kw + s - seq_len(kw)]))

  # The first allocation also fixes the random stream for the AR(1) proposal.
  weights <- I[kw + seq_len(km)] * M[seq_len(km), 1]
  allocation <- bal.sample(D[1], weights / sum(weights))$mult
  B <- floor(apply(M[, -1], 1, sum) * I[-seq_len(kw)])
  B[seq_len(km)] <- B[seq_len(km)] + allocation
  list(I = I, B = B, A.1 = allocation[-1], L = L)
}

# Smooth the seed infections, propagate the model's renewal law and
# condition the resulting proposal means on the observed detections.
proposal_means <- function(I, L, D, M, w, iter, renew) {
  kw <- length(w)
  km <- length(L) - length(D) + 1L
  seed <- seq_len(kw)
  x <- seq_len(km + kw + 3L)
  psi <- numeric(length(I))
  psi[seed] <- smooth.spline(x, sqrt(I[x]), df = 5)$y[seed]^2
  for (s in seq_along(L)) {
    psi[kw + s] <- renew(sum(w * psi[kw + s - seed]), L[s])
  }
  f.EM(D, M, em.iter = iter, psi[-seed])$psi[, iter + 1]
}
